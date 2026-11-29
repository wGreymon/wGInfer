#pragma once

#include "wginfer.h"
#include <cstddef>

namespace wginfer::ops::nvidia {

void rope(std::byte *out, const std::byte *in, const int64_t *pos_ids,
          wginferDataType_t type, size_t seqlen, size_t nhead, size_t head_dim,
          float theta);

void split_qkv_rope(std::byte *q, std::byte *k, std::byte *v, const std::byte *packed, const int64_t *pos,
                    wginferDataType_t dtype, size_t rows, size_t q_heads, size_t kv_heads, size_t dim, float theta);

} // namespace wginfer::ops::nvidia
