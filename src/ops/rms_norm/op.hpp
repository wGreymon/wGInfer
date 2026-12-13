#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer::ops {
void rms_norm(tensor_t out, tensor_t in, tensor_t weight, float eps);
void fused_add_rms_norm(tensor_t out, tensor_t residual, tensor_t addend, tensor_t weight, float eps);
}
