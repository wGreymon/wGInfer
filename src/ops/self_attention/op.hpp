#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer { class KVPageTable; }

namespace wginfer::ops {
void self_attention(tensor_t attn_val, tensor_t q, tensor_t k, tensor_t v, float scale);
void paged_self_attention(tensor_t out, tensor_t q, const KVPageTable &pages, size_t layer, size_t total_len, float scale);
void batched_paged_decode_attention(
    tensor_t out,
    tensor_t q,
    tensor_t k_cache,
    tensor_t v_cache,
    tensor_t page_tables,
    tensor_t total_lens,
    size_t page_size,
    size_t max_total_len,
    float scale);
}
