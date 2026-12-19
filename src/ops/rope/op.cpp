#include "op.hpp"
#include "../rearrange/op.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../utils.hpp"

#include <cstring>

#include "cpu/rope_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rope_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/rope_metax.hpp"
#endif

namespace wginfer::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta) {
    // 1. 参数校验
    CHECK_SAME_DEVICE(out, in, pos_ids);
    CHECK_SAME_SHAPE(out->shape(), in->shape());
    CHECK_SAME_DTYPE(out->dtype(), in->dtype());
    ASSERT(out->isContiguous() && in->isContiguous() && pos_ids->isContiguous(),
           "RoPE: all tensors must be contiguous.");

    CHECK_ARGUMENT(out->ndim() == 3, "RoPE: out must be 3D [seqlen, nhead, d].");
    CHECK_ARGUMENT(pos_ids->ndim() == 1, "RoPE: pos_ids must be 1D [seqlen].");
    CHECK_ARGUMENT(pos_ids->dtype() == WGINFER_DTYPE_I64, "RoPE: pos_ids must be int64.");
    CHECK_ARGUMENT(theta > 0.0f, "RoPE: theta must be positive.");

    const size_t seqlen = out->shape()[0];
    const size_t nhead = out->shape()[1];
    const size_t d = out->shape()[2];
    CHECK_ARGUMENT((d % 2) == 0, "RoPE: head_dim must be even.");
    CHECK_ARGUMENT(pos_ids->shape()[0] == seqlen, "RoPE: pos_ids shape must match seqlen.");

    // 2. 设置设备上下文
    wginfer::core::context().setDevice(out->deviceType(), out->deviceId());

    switch (out->deviceType()) {
    case WGINFER_DEVICE_CPU:
        return cpu::rope(out->data(),
                         in->data(),
                         reinterpret_cast<const int64_t *>(pos_ids->data()),
                         out->dtype(),
                         seqlen,
                         nhead,
                         d,
                         theta);
#ifdef ENABLE_NVIDIA_API
    case WGINFER_DEVICE_NVIDIA:
        return nvidia::rope(out->data(),
                            in->data(),
                            reinterpret_cast<const int64_t *>(pos_ids->data()),
                            out->dtype(),
                            seqlen,
                            nhead,
                            d,
                            theta);
#endif
#ifdef ENABLE_METAX_API
    case WGINFER_DEVICE_METAX:
        return metax::rope(out->data(),
                           in->data(),
                           reinterpret_cast<const int64_t *>(pos_ids->data()),
                           out->dtype(),
                           seqlen,
                           nhead,
                           d,
                           theta);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
// One packed [token, Q heads | K heads | V heads, dim] projection feeds all three destinations.
void split_qkv_rope(tensor_t q, tensor_t k, tensor_t v, tensor_t packed, tensor_t pos_ids, float theta) {
    CHECK_SAME_DEVICE(q, k, v, packed, pos_ids);
    CHECK_SAME_DTYPE(q->dtype(), k->dtype(), v->dtype(), packed->dtype());
    CHECK_ARGUMENT(q->ndim() == 3 && k->ndim() == 3 && v->shape() == k->shape() && packed->ndim() == 3,
                   "split_qkv_rope expects [tokens, heads, dim] tensors");
    const size_t rows = q->shape()[0], q_heads = q->shape()[1], kv_heads = k->shape()[1], dim = q->shape()[2];
    CHECK_ARGUMENT(q_heads > 0 && kv_heads > 0 && k->shape()[0] == rows && k->shape()[2] == dim && dim % 2 == 0 && theta > 0 &&
                   packed->shape()[0] == rows && packed->shape()[1] == q_heads + 2 * kv_heads &&
                   packed->shape()[2] == dim, "incompatible packed Q/K/V layout");
    CHECK_ARGUMENT(pos_ids->ndim() == 1 && pos_ids->numel() == rows && pos_ids->dtype() == WGINFER_DTYPE_I64,
                   "split_qkv_rope requires one int64 position per token");
    CHECK_ARGUMENT(q->isContiguous() && k->isContiguous() && v->isContiguous() && packed->isContiguous() &&
                   pos_ids->isContiguous(), "split_qkv_rope requires contiguous tensors");
    if (rows == 0) return;
#ifdef ENABLE_NVIDIA_API
    if (q->deviceType() == WGINFER_DEVICE_NVIDIA) {
        core::context().setDevice(q->deviceType(), q->deviceId());
        return nvidia::split_qkv_rope(q->data(), k->data(), v->data(), packed->data(),
                                      reinterpret_cast<const int64_t *>(pos_ids->data()), q->dtype(),
                                      rows, q_heads, kv_heads, dim, theta);
    }
#endif
    rope(q, packed->slice(1, 0, q_heads)->contiguous(), pos_ids, theta);
    rope(k, packed->slice(1, q_heads, q_heads + kv_heads)->contiguous(), pos_ids, theta);
    rearrange(v, packed->slice(1, q_heads + kv_heads, q_heads + 2 * kv_heads));
}

void split_qkv_rope_paged(tensor_t q, tensor_t k_cache, tensor_t v_cache, tensor_t packed,
                          tensor_t pos_ids, tensor_t slot_mapping, float theta) {
    CHECK_SAME_DEVICE(q, k_cache, v_cache, packed, pos_ids, slot_mapping);
    CHECK_SAME_DTYPE(q->dtype(), k_cache->dtype(), v_cache->dtype(), packed->dtype());
    CHECK_ARGUMENT(q->ndim() == 3 && k_cache->ndim() == 3 && v_cache->shape() == k_cache->shape() &&
                   packed->ndim() == 3, "split_qkv_rope_paged expects [tokens, heads, dim] tensors");
    const size_t rows = q->shape()[0];
    const size_t q_heads = q->shape()[1];
    const size_t kv_heads = k_cache->shape()[1];
    const size_t total_slots = k_cache->shape()[0];
    const size_t dim = q->shape()[2];
    CHECK_ARGUMENT(q_heads > 0 && kv_heads > 0 && k_cache->shape()[2] == dim && dim > 0 && (dim % 2) == 0 &&
                   theta > 0.0f && packed->shape()[0] == rows &&
                   packed->shape()[1] == q_heads + 2 * kv_heads && packed->shape()[2] == dim,
                   "incompatible packed Q/K/V or paged cache layout");
    CHECK_ARGUMENT(pos_ids->ndim() == 1 && pos_ids->numel() == rows && pos_ids->dtype() == WGINFER_DTYPE_I64,
                   "split_qkv_rope_paged requires one int64 position per token");
    CHECK_ARGUMENT(slot_mapping->ndim() == 1 && slot_mapping->numel() == rows &&
                   slot_mapping->dtype() == WGINFER_DTYPE_I64,
                   "split_qkv_rope_paged requires one int64 slot per token");
    CHECK_ARGUMENT(q->isContiguous() && k_cache->isContiguous() && v_cache->isContiguous() &&
                   packed->isContiguous() && pos_ids->isContiguous() && slot_mapping->isContiguous(),
                   "split_qkv_rope_paged requires contiguous tensors");
    if (rows == 0) return;
#ifdef ENABLE_NVIDIA_API
    if (q->deviceType() == WGINFER_DEVICE_NVIDIA) {
        core::context().setDevice(q->deviceType(), q->deviceId());
        return nvidia::split_qkv_rope_paged(q->data(), k_cache->data(), v_cache->data(), packed->data(),
                                            reinterpret_cast<const int64_t *>(pos_ids->data()),
                                            reinterpret_cast<const int64_t *>(slot_mapping->data()),
                                            q->dtype(), rows, total_slots, q_heads, kv_heads, dim, theta);
    }
#endif
    rope(q, packed->slice(1, 0, q_heads)->contiguous(), pos_ids, theta);
    auto k_tmp = Tensor::create({rows, kv_heads, dim}, q->dtype(), q->deviceType(), q->deviceId());
    rope(k_tmp, packed->slice(1, q_heads, q_heads + kv_heads)->contiguous(), pos_ids, theta);
    const auto *slots = reinterpret_cast<const int64_t *>(slot_mapping->data());
    const size_t row_bytes = kv_heads * dim * q->elementSize();
    const size_t packed_stride = (q_heads + 2 * kv_heads) * dim * q->elementSize();
    const size_t v_offset = (q_heads + kv_heads) * dim * q->elementSize();
    auto *k_dst_base = k_cache->data();
    auto *v_dst_base = v_cache->data();
    const auto *k_src_base = k_tmp->data();
    const auto *packed_base = packed->data();
    for (size_t t = 0; t < rows; ++t) {
        const int64_t slot = slots[t];
        CHECK_ARGUMENT(slot >= 0 && static_cast<size_t>(slot) < total_slots,
                       "split_qkv_rope_paged: slot out of range");
        std::memcpy(k_dst_base + static_cast<size_t>(slot) * row_bytes, k_src_base + t * row_bytes, row_bytes);
        std::memcpy(v_dst_base + static_cast<size_t>(slot) * row_bytes,
                    packed_base + t * packed_stride + v_offset, row_bytes);
    }
}
} // namespace wginfer::ops
