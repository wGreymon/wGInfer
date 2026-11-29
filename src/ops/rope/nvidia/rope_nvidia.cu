#include "rope_nvidia.cuh"

#include "../../../utils.hpp"
#include "../../../utils/gpu_utils.hpp"

#include <cmath>
#include <type_traits>

namespace {

// 将不同 T 转为 float 做计算
template <typename T> __device__ __forceinline__ float to_float_t(T v) {
  return static_cast<float>(v);
}
template <> __device__ __forceinline__ float to_float_t(half v) {
  return __half2float(v);
}
template <> __device__ __forceinline__ float to_float_t(__nv_bfloat16 v) {
  return __bfloat162float(v);
}

// 将 float 转回不同 T
template <typename T> __device__ __forceinline__ T from_float_t(float v) {
  return static_cast<T>(v);
}
template <> __device__ __forceinline__ half from_float_t<half>(float v) {
  return __float2half(v);
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_float_t<__nv_bfloat16>(float v) {
  return __float2bfloat16(v);
}

template <typename T>
__device__ void rotate_head(T *out, const T *in, float pos_val, size_t head_dim, float theta) {
  const size_t half = head_dim / 2;
  for (size_t j = threadIdx.x; j < half; j += blockDim.x) {
    const float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(head_dim);
    const float denom = powf(theta, exponent);
    const float phi = pos_val / denom;
    const float sinv = sinf(phi);
    const float cosv = cosf(phi);

    const float a = to_float_t(in[j]);
    const float b = to_float_t(in[j + half]);

    const float outa = a * cosv - b * sinv;
    const float outb = b * cosv + a * sinv;

    out[j] = from_float_t<T>(outa);
    out[j + half] = from_float_t<T>(outb);
  }
}

template <typename T>
__global__ void rope_kernel(T *out, const T *in, const int64_t *pos_ids,
                            size_t nhead, size_t head_dim, float theta) {
    const size_t head = blockIdx.x;
    rotate_head(out + head * head_dim, in + head * head_dim,
                to_float_t(pos_ids[head / nhead]), head_dim, theta);
}

template <typename T>
__global__ void split_rope_kernel(T *q, T *k, T *v, const T *packed, const int64_t *pos,
                                  size_t q_heads, size_t kv_heads, size_t dim, float theta) {
    const size_t heads = q_heads + 2 * kv_heads;
    const size_t token = blockIdx.x / heads;
    const size_t head = blockIdx.x % heads;
    const T *src = packed + static_cast<size_t>(blockIdx.x) * dim;
    if (head < q_heads) {
        rotate_head(q + (token * q_heads + head) * dim, src, to_float_t(pos[token]), dim, theta);
    } else if (head < q_heads + kv_heads) {
        rotate_head(k + (token * kv_heads + head - q_heads) * dim, src, to_float_t(pos[token]), dim, theta);
    } else {
        T *dst = v + (token * kv_heads + head - q_heads - kv_heads) * dim;
        for (size_t i = threadIdx.x; i < dim; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

} // namespace

namespace wginfer::ops::nvidia {

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          wginferDataType_t type, size_t seqlen, size_t nhead, size_t head_dim,
          float theta) {
  if (seqlen == 0 || nhead == 0 || head_dim == 0) {
    return;
  }

  const size_t total_heads = seqlen * nhead;
  constexpr int block_size = 256;
  const int grid_size = static_cast<int>(total_heads);

  switch (type) {
  case WGINFER_DTYPE_F32:
    rope_kernel<float><<<grid_size, block_size>>>(
        reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
        pos_ids, nhead, head_dim, theta);
    break;
  case WGINFER_DTYPE_F16:
    rope_kernel<half><<<grid_size, block_size>>>(
        reinterpret_cast<half *>(out), reinterpret_cast<const half *>(in),
        pos_ids, nhead, head_dim, theta);
    break;
  case WGINFER_DTYPE_BF16:
    rope_kernel<__nv_bfloat16>
        <<<grid_size, block_size>>>(reinterpret_cast<__nv_bfloat16 *>(out),
                                    reinterpret_cast<const __nv_bfloat16 *>(in),
                                    pos_ids, nhead, head_dim, theta);
    break;
  default:
    EXCEPTION_UNSUPPORTED_DATATYPE(type);
  }

  CUDA_CHECK(cudaGetLastError());
}

void split_qkv_rope(std::byte *q, std::byte *k, std::byte *v, const std::byte *packed, const int64_t *pos,
                    wginferDataType_t dtype, size_t rows, size_t q_heads, size_t kv_heads, size_t dim, float theta) {
    const size_t blocks = rows * (q_heads + 2 * kv_heads);
    if (blocks == 0) return;
    auto launch = [&](auto *query) {
        using T = std::remove_pointer_t<decltype(query)>;
        split_rope_kernel<<<blocks, 128>>>(query, reinterpret_cast<T *>(k), reinterpret_cast<T *>(v),
                                           reinterpret_cast<const T *>(packed), pos, q_heads, kv_heads, dim, theta);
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
