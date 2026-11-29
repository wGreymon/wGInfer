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

} // namespace wginfer::ops::nvidia

