#include "rope_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

template <typename T>
__device__ void rotate_head(T *out, const T *in, const T *bias, float pos_val, size_t head_dim, float theta) {
    const size_t half = head_dim / 2;
    for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
        const float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(head_dim);
        const float denom = powf(theta, exponent);
        const float phi = pos_val / denom;
        float sinv, cosv;
        sincosf(phi, &sinv, &cosv);

        float a = to_float(in[j]);
        float b = to_float(in[j + half]);
        if (bias != nullptr) {
            a = to_float(from_float<T>(a + to_float(bias[j])));
            b = to_float(from_float<T>(b + to_float(bias[j + half])));
        }

        const float outa = a * cosv - b * sinv;
        const float outb = b * cosv + a * sinv;

        out[j] = from_float<T>(outa);
        out[j + half] = from_float<T>(outb);
    }
}

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            size_t nhead, size_t head_dim, float theta) {
    const size_t head = blockIdx.x;
    rotate_head(out + head * head_dim, in + head * head_dim, static_cast<const T *>(nullptr),
                to_float(pos_ids[head / nhead]), head_dim, theta);
}

template <typename T>
__global__ void split_rope_kernel(T *q, T *k, T *v, const T *packed, const int64_t *pos,
                                  size_t q_heads, size_t kv_heads, size_t dim, float theta) {
    const size_t heads = q_heads + 2 * kv_heads;
    const size_t token = blockIdx.x / heads;
    const size_t head = blockIdx.x % heads;
    const T *src = packed + static_cast<size_t>(blockIdx.x) * dim;
    if (head < q_heads) {
        rotate_head(q + (token * q_heads + head) * dim, src, static_cast<const T *>(nullptr),
                    to_float(pos[token]), dim, theta);
    } else if (head < q_heads + kv_heads) {
        rotate_head(k + (token * kv_heads + head - q_heads) * dim, src, static_cast<const T *>(nullptr),
                    to_float(pos[token]), dim, theta);
    } else {
        T *dst = v + (token * kv_heads + head - q_heads - kv_heads) * dim;
        for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

template <typename T>
__global__ void split_rope_token_kernel(T *q, T *k, T *v, const T *packed, const int64_t *pos,
                                        size_t q_heads, size_t kv_heads, size_t dim, float theta) {
    const size_t token = blockIdx.x;
    const size_t half = dim / 2;
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];

    const float pos_val = static_cast<float>(pos[token]);
    if (threadIdx.x < half) {
        const float exponent = (2.0f * static_cast<float>(threadIdx.x)) / static_cast<float>(dim);
        const float phi = pos_val / powf(theta, exponent);
        sincosf(phi, &s_sin[threadIdx.x], &s_cos[threadIdx.x]);
    }
    __syncthreads();

    const size_t total_heads = q_heads + 2 * kv_heads;
    const size_t rot_heads = q_heads + kv_heads;
    const size_t rot_pairs = rot_heads * half;
    const T *token_packed = packed + token * total_heads * dim;
    T *q_tok = q + token * q_heads * dim;
    T *k_tok = k + token * kv_heads * dim;
    T *v_tok = v + token * kv_heads * dim;

    for (size_t idx = threadIdx.x; idx < rot_pairs; idx += blockDim.x) {
        const size_t h = idx / half;
        const size_t j = idx % half;
        const float cosv = s_cos[j];
        const float sinv = s_sin[j];
        const T *src_h = token_packed + h * dim;
        T *dst_h = (h < q_heads) ? (q_tok + h * dim) : (k_tok + (h - q_heads) * dim);
        const float a = to_float(src_h[j]);
        const float b = to_float(src_h[j + half]);
        dst_h[j] = from_float<T>(a * cosv - b * sinv);
        dst_h[j + half] = from_float<T>(b * cosv + a * sinv);
    }

    const T *v_src = token_packed + rot_heads * dim;
    const size_t v_elems = kv_heads * dim;
    constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
    if ((v_elems % VEC) == 0 &&
        ((reinterpret_cast<uintptr_t>(v_tok) | reinterpret_cast<uintptr_t>(v_src)) & 0xF) == 0) {
        const size_t n_packs = v_elems / VEC;
        const auto *src_u4 = reinterpret_cast<const uint4 *>(v_src);
        auto *dst_u4 = reinterpret_cast<uint4 *>(v_tok);
        for (size_t i = threadIdx.x; i < n_packs; i += blockDim.x) {
            dst_u4[i] = src_u4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < v_elems; i += blockDim.x) {
            v_tok[i] = v_src[i];
        }
    }
}

template <typename T>
__global__ void split_rope_decode_kernel(T *q, T *k_cache, T *v_cache, const T *packed,
                                         const T *bias, const int64_t *pos, const int64_t *write_row,
                                         size_t q_heads, size_t kv_heads, size_t dim, float theta) {
    const size_t head = blockIdx.x;
    const T *src = packed + head * dim;
    const T *head_bias = bias ? (bias + head * dim) : nullptr;
    const size_t row = static_cast<size_t>(*write_row);
    if (head < q_heads) {
        rotate_head(q + head * dim, src, head_bias, to_float(*pos), dim, theta);
    } else if (head < q_heads + kv_heads) {
        rotate_head(k_cache + (row * kv_heads + (head - q_heads)) * dim, src, head_bias,
                    to_float(*pos), dim, theta);
    } else {
        T *dst = v_cache + (row * kv_heads + (head - q_heads - kv_heads)) * dim;
        constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
        if (!head_bias && (dim % VEC) == 0 &&
            ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 0xF) == 0) {
            const size_t n_packs = dim / VEC;
            const auto *src_u4 = reinterpret_cast<const uint4 *>(src);
            auto *dst_u4 = reinterpret_cast<uint4 *>(dst);
            for (size_t i = threadIdx.x; i < n_packs; i += blockDim.x) {
                dst_u4[i] = src_u4[i];
            }
        } else {
            for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
                dst[i] = head_bias ? from_float<T>(to_float(src[i]) + to_float(head_bias[i])) : src[i];
            }
        }
    }
}

template <typename T>
__global__ void split_rope_paged_token_kernel(T *q, T *k_cache, T *v_cache, const T *packed,
                                              const int64_t *pos, const int64_t *slot_mapping,
                                              size_t total_slots, size_t q_heads, size_t kv_heads,
                                              size_t dim, float theta) {
    const size_t token = blockIdx.x;
    const size_t half = dim / 2;
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];

    const float pos_val = static_cast<float>(pos[token]);
    if (threadIdx.x < half) {
        const float exponent = (2.0f * static_cast<float>(threadIdx.x)) / static_cast<float>(dim);
        const float phi = pos_val / powf(theta, exponent);
        sincosf(phi, &s_sin[threadIdx.x], &s_cos[threadIdx.x]);
    }
    __syncthreads();

    const int64_t slot = slot_mapping[token];
    const bool valid_slot = (slot >= 0) && (static_cast<size_t>(slot) < total_slots);
    const size_t total_heads = q_heads + 2 * kv_heads;
    const size_t rot_heads = q_heads + kv_heads;
    const T *token_packed = packed + token * total_heads * dim;
    T *q_tok = q + token * q_heads * dim;
    T *k_tok = valid_slot ? (k_cache + static_cast<size_t>(slot) * kv_heads * dim) : nullptr;
    T *v_tok = valid_slot ? (v_cache + static_cast<size_t>(slot) * kv_heads * dim) : nullptr;

    const size_t rot_pairs = (valid_slot ? rot_heads : q_heads) * half;
    for (size_t idx = threadIdx.x; idx < rot_pairs; idx += blockDim.x) {
        const size_t h = idx / half;
        const size_t j = idx % half;
        const float cosv = s_cos[j];
        const float sinv = s_sin[j];
        const T *src_h = token_packed + h * dim;
        T *dst_h = (h < q_heads) ? (q_tok + h * dim) : (k_tok + (h - q_heads) * dim);
        const float a = to_float(src_h[j]);
        const float b = to_float(src_h[j + half]);
        dst_h[j] = from_float<T>(a * cosv - b * sinv);
        dst_h[j + half] = from_float<T>(b * cosv + a * sinv);
    }

    if (!valid_slot) {
        return;
    }

    const T *v_src = token_packed + rot_heads * dim;
    const size_t v_elems = kv_heads * dim;
    constexpr int VEC = static_cast<int>(sizeof(uint4) / sizeof(T));
    if ((v_elems % VEC) == 0 &&
        ((reinterpret_cast<uintptr_t>(v_tok) | reinterpret_cast<uintptr_t>(v_src)) & 0xF) == 0) {
        const size_t n_packs = v_elems / VEC;
        const auto *src_u4 = reinterpret_cast<const uint4 *>(v_src);
        auto *dst_u4 = reinterpret_cast<uint4 *>(v_tok);
        for (size_t i = threadIdx.x; i < n_packs; i += blockDim.x) {
            dst_u4[i] = src_u4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < v_elems; i += blockDim.x) {
            v_tok[i] = v_src[i];
        }
    }
}

template <typename T>
__global__ void split_rope_paged_head_kernel(T *q, T *k_cache, T *v_cache, const T *packed,
                                             const int64_t *pos, const int64_t *slot_mapping,
                                             size_t total_slots, size_t q_heads, size_t kv_heads,
                                             size_t dim, float theta) {
    const size_t heads = q_heads + 2 * kv_heads;
    const size_t token = blockIdx.x / heads;
    const size_t head = blockIdx.x % heads;
    const T *src = packed + static_cast<size_t>(blockIdx.x) * dim;
    if (head < q_heads) {
        rotate_head(q + (token * q_heads + head) * dim, src, static_cast<const T *>(nullptr),
                    to_float(pos[token]), dim, theta);
        return;
    }
    const int64_t slot = slot_mapping[token];
    if (slot < 0 || static_cast<size_t>(slot) >= total_slots) {
        return;
    }
    const size_t kv_base = static_cast<size_t>(slot) * kv_heads;
    if (head < q_heads + kv_heads) {
        rotate_head(k_cache + (kv_base + (head - q_heads)) * dim, src, static_cast<const T *>(nullptr),
                    to_float(pos[token]), dim, theta);
    } else {
        T *dst = v_cache + (kv_base + (head - q_heads - kv_heads)) * dim;
        for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

} // namespace

namespace wginfer::ops::nvidia {

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          wginferDataType_t type, size_t seqlen, size_t nhead, size_t head_dim,
          float theta, wginferStream_t stream) {
    if (seqlen == 0 || nhead == 0 || head_dim == 0) {
        return;
    }

    const size_t total_heads = seqlen * nhead;
    constexpr int block_size = 256;
    const int grid_size = static_cast<int>(total_heads);
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);

    switch (type) {
    case WGINFER_DTYPE_F32:
        rope_kernel<float><<<grid_size, block_size, 0, cuda_stream>>>(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            pos_ids, nhead, head_dim, theta);
        break;
    case WGINFER_DTYPE_F16:
        rope_kernel<half><<<grid_size, block_size, 0, cuda_stream>>>(
            reinterpret_cast<half *>(out), reinterpret_cast<const half *>(in),
            pos_ids, nhead, head_dim, theta);
        break;
    case WGINFER_DTYPE_BF16:
        rope_kernel<__nv_bfloat16>
            <<<grid_size, block_size, 0, cuda_stream>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                        reinterpret_cast<const __nv_bfloat16 *>(in),
                                        pos_ids, nhead, head_dim, theta);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(type);
    }

    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_rope(std::byte *q, std::byte *k, std::byte *v, const std::byte *packed, const int64_t *pos,
                    wginferDataType_t dtype, size_t rows, size_t q_heads, size_t kv_heads, size_t dim, float theta,
                    wginferStream_t stream) {
    if (rows == 0 || dim == 0) return;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *query) {
        using T = std::remove_pointer_t<decltype(query)>;
        if (dim / 2 <= 256) {
            split_rope_token_kernel<<<rows, 256, 0, cuda_stream>>>(
                query, reinterpret_cast<T *>(k), reinterpret_cast<T *>(v),
                reinterpret_cast<const T *>(packed), pos, q_heads, kv_heads, dim, theta);
        } else {
            const size_t blocks = rows * (q_heads + 2 * kv_heads);
            split_rope_kernel<<<blocks, 128, 0, cuda_stream>>>(
                query, reinterpret_cast<T *>(k), reinterpret_cast<T *>(v),
                reinterpret_cast<const T *>(packed), pos, q_heads, kv_heads, dim, theta);
        }
    };
    switch (dtype) {
    case WGINFER_DTYPE_F32: launch(reinterpret_cast<float *>(q)); break;
    case WGINFER_DTYPE_F16: launch(reinterpret_cast<half *>(q)); break;
    case WGINFER_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(q)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_rope_decode(std::byte *q, std::byte *k_cache, std::byte *v_cache,
                           const std::byte *packed, const int64_t *pos, const int64_t *write_row,
                           wginferDataType_t dtype, size_t q_heads, size_t kv_heads,
                           size_t dim, float theta, wginferStream_t stream,
                           const std::byte *bias) {
    const size_t blocks = q_heads + 2 * kv_heads;
    if (blocks == 0) return;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *query) {
        using T = std::remove_pointer_t<decltype(query)>;
        split_rope_decode_kernel<<<blocks, 128, 0, cuda_stream>>>(
            query, reinterpret_cast<T *>(k_cache), reinterpret_cast<T *>(v_cache),
            reinterpret_cast<const T *>(packed), reinterpret_cast<const T *>(bias),
            pos, write_row, q_heads, kv_heads, dim, theta);
    };
    switch (dtype) {
    case WGINFER_DTYPE_F32: launch(reinterpret_cast<float *>(q)); break;
    case WGINFER_DTYPE_F16: launch(reinterpret_cast<half *>(q)); break;
    case WGINFER_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(q)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

void split_qkv_rope_paged(std::byte *q, std::byte *k_cache, std::byte *v_cache,
                          const std::byte *packed, const int64_t *pos, const int64_t *slot_mapping,
                          wginferDataType_t dtype, size_t rows, size_t total_slots,
                          size_t q_heads, size_t kv_heads, size_t dim, float theta,
                          wginferStream_t stream) {
    if (rows == 0 || dim == 0) return;
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    auto launch = [&](auto *query) {
        using T = std::remove_pointer_t<decltype(query)>;
        if (dim / 2 <= 256) {
            split_rope_paged_token_kernel<<<rows, 256, 0, cuda_stream>>>(
                query, reinterpret_cast<T *>(k_cache), reinterpret_cast<T *>(v_cache),
                reinterpret_cast<const T *>(packed), pos, slot_mapping,
                total_slots, q_heads, kv_heads, dim, theta);
        } else {
            const size_t blocks = rows * (q_heads + 2 * kv_heads);
            split_rope_paged_head_kernel<<<blocks, 128, 0, cuda_stream>>>(
                query, reinterpret_cast<T *>(k_cache), reinterpret_cast<T *>(v_cache),
                reinterpret_cast<const T *>(packed), pos, slot_mapping,
                total_slots, q_heads, kv_heads, dim, theta);
        }
    };
    switch (dtype) {
    case WGINFER_DTYPE_F32: launch(reinterpret_cast<float *>(q)); break;
    case WGINFER_DTYPE_F16: launch(reinterpret_cast<half *>(q)); break;
    case WGINFER_DTYPE_BF16: launch(reinterpret_cast<__nv_bfloat16 *>(q)); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
