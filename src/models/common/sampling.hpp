#pragma once

#include "../../device/runtime_api.hpp"
#include "../../tensor/tensor.hpp"

#include <cstdint>
#include <vector>

namespace wginfer::models {

int64_t argmax_host(const std::vector<float> &vals);

std::vector<float> tensor_to_host_f32(const tensor_t &tensor, const WginferRuntimeAPI *api);

int64_t sample_from_logits(
    const std::vector<float> &logits,
    int top_k,
    float top_p,
    float temperature);

} // namespace wginfer::models
