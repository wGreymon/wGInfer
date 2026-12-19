#pragma once

#include "wginfer.h"
#include <cstddef>
#include <cstdint>

namespace wginfer::ops::cpu {
void self_attention(std::byte *attn_val,
                    const std::byte *q,
                    const std::byte *k,
                    const std::byte *v,
                    wginferDataType_t dtype,
                    size_t seqlen,
                    size_t nhead,
                    size_t nkvhead,
                    size_t d,
                    size_t dv,
                    size_t total_len,
                    float scale, const int32_t *page_ids = nullptr, size_t page_size = 0);

void batched_paged_decode_attention(
    std::byte *attn_val,
    const std::byte *q,
    const std::byte *k_cache,
    const std::byte *v_cache,
    const int32_t *page_tables,
    const int32_t *total_lens,
    wginferDataType_t dtype,
    size_t batch,
    size_t nhead,
    size_t nkvhead,
    size_t d,
    size_t dv,
    size_t max_pages,
    size_t page_size,
    float scale);
} // namespace wginfer::ops::cpu
