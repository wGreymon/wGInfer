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
} // namespace wginfer::ops::cpu
