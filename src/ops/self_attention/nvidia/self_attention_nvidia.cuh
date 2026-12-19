#pragma once

#include "wginfer.h"
#include <cstddef>
#include <cstdint>

namespace wginfer::ops::nvidia {

bool try_prefill_attention(std::byte *out, const std::byte *q, const std::byte *k, const std::byte *v,
                           wginferDataType_t dtype, size_t queries, size_t heads, size_t kv_heads,
                           size_t d, size_t dv, size_t keys, float scale, const int32_t *pages, size_t page_size);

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
                    float scale, const int32_t *page_ids = nullptr, size_t page_size = 0);

void paged_decode_attention_device(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    float *partials, wginferDataType_t type, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    const size_t *total_len_ptr, float scale, const int32_t *page_ids, size_t page_size,
    size_t max_splits, wginferStream_t stream = nullptr);

void contiguous_decode_attention_device(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    float *partials, wginferDataType_t type, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    const size_t *total_len_ptr, float scale, size_t max_splits, wginferStream_t stream = nullptr,
    const std::byte *gate = nullptr);

void batched_paged_decode_attention(
    std::byte *attn_val, const std::byte *q, const std::byte *k_cache, const std::byte *v_cache,
    const int32_t *page_tables, const int32_t *total_lens, wginferDataType_t type,
    size_t batch, size_t nhead, size_t nkvhead, size_t d, size_t dv,
    size_t max_pages, size_t page_size, size_t max_total_len, float scale,
    wginferStream_t stream = nullptr);

} // namespace wginfer::ops::nvidia

