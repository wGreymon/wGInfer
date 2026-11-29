#include "op.hpp"
#include "../../kv_cache/page_pool.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../utils.hpp"

#include "cpu/self_attention_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/self_attention_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/self_attention_metax.hpp"
#endif

// Q: [seqlen, nhead, d], K: [total_len, nkvhead, d], V: [total_len, nkvhead, dv], attn_val: [seqlen, nhead, dv]
namespace wginfer::ops {
namespace {
void attend(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale,
            const int32_t *page_ids = nullptr, size_t page_size = 0, size_t paged_len = 0) {
    // 1. 参数校验
    CHECK_SAME_DEVICE(attn_val, q, k, v);
    CHECK_SAME_DTYPE(attn_val->dtype(), q->dtype(), k->dtype(), v->dtype());
    CHECK_ARGUMENT(attn_val->ndim() == 3 && q->ndim() == 3 && k->ndim() == 3 && v->ndim() == 3,
                  "self_attention: all tensors must be 3D");
    CHECK_ARGUMENT(attn_val->shape()[0] == q->shape()[0], "self_attention: seqlen of attn_val and q must match");
    CHECK_ARGUMENT(attn_val->shape()[1] == q->shape()[1], "self_attention: nhead of attn_val and q must match");
    CHECK_ARGUMENT(q->shape()[2] == k->shape()[2], "self_attention: d of q and k must match");
    CHECK_ARGUMENT(attn_val->shape()[2] == v->shape()[2], "self_attention: dv of attn_val and v must match");
    CHECK_ARGUMENT(k->shape()[0] == v->shape()[0] && k->shape()[1] == v->shape()[1],
                  "self_attention: total_len and nkvhead of k and v must match");
    CHECK_ARGUMENT(k->shape()[1] > 0 && (q->shape()[1] % k->shape()[1]) == 0, "self_attention: nhead must be divisible by nkvhead (GQA)");
    ASSERT(attn_val->isContiguous() && q->isContiguous() && k->isContiguous() && v->isContiguous(),
           "self_attention: all tensors must be contiguous");

    const size_t seqlen = q->shape()[0];
    const size_t nhead = q->shape()[1];
    const size_t d = q->shape()[2];
    const size_t nkvhead = k->shape()[1];
    const size_t dv = v->shape()[2];
    const size_t total_len = page_ids ? paged_len : k->shape()[0];

    // 2. 设置设备上下文
    wginfer::core::context().setDevice(attn_val->deviceType(), attn_val->deviceId());

    // 3. 设备分发
    switch (attn_val->deviceType()) {
    case WGINFER_DEVICE_CPU:
        return cpu::self_attention(attn_val->data(), q->data(), k->data(), v->data(),
                                   attn_val->dtype(), seqlen, nhead, nkvhead, d, dv, total_len, scale, page_ids, page_size);
#ifdef ENABLE_NVIDIA_API
    case WGINFER_DEVICE_NVIDIA:
        return nvidia::self_attention(attn_val->data(),
                                      q->data(),
                                      k->data(),
                                      v->data(),
                                      attn_val->dtype(),
                                      seqlen,
                                      nhead,
                                      nkvhead,
                                      d,
                                      dv,
                                      total_len,
                                      scale, page_ids, page_size);
#endif
#ifdef ENABLE_METAX_API
    case WGINFER_DEVICE_METAX:
        return metax::self_attention(attn_val->data(),
                                     q->data(),
                                     k->data(),
                                     v->data(),
                                     attn_val->dtype(),
                                     seqlen,
                                     nhead,
                                     nkvhead,
                                     d,
                                     dv,
                                     total_len,
                                     scale);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace

void self_attention(tensor_t out, tensor_t q, tensor_t k, tensor_t v, float scale) {
    attend(out, q, k, v, scale);
}

void paged_self_attention(tensor_t out, tensor_t q, const KVPageTable &pages, size_t layer,
                          size_t total_len, float scale) {
    const auto &pool = pages.pool();
    CHECK_ARGUMENT(total_len > 0 && total_len <= pages.ids().size() * pool.pageSize(),
                   "paged attention exceeds the request page table");
    auto keys = pool.keys(layer), values = pool.values(layer);
    if (pages.contiguous()) {
        const size_t start = static_cast<size_t>(pages.ids().front()) * pool.pageSize();
        return self_attention(out, q, keys->slice(0, start, start + total_len),
                              values->slice(0, start, start + total_len), scale);
    }
    attend(out, q, keys, values, scale, pages.backendIds(), pool.pageSize(), total_len);
}
} // namespace wginfer::ops
