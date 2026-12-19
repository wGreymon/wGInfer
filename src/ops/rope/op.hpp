#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer::ops {
void rope(tensor_t out, tensor_t in, tensor_t pos_ids, float theta);
void split_qkv_rope(tensor_t q, tensor_t k, tensor_t v, tensor_t packed, tensor_t pos_ids, float theta);
void split_qkv_rope_paged(tensor_t q, tensor_t k_cache, tensor_t v_cache, tensor_t packed,
                          tensor_t pos_ids, tensor_t slot_mapping, float theta);
}
