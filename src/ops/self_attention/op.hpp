#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer { class KVPageTable; }

namespace wginfer::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale);
void paged_self_attention(tensor_t out, tensor_t q, const KVPageTable &pages, size_t layer, size_t total_len, float scale);
}
