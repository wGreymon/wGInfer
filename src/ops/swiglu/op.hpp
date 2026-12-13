#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer::ops {
// For each contiguous input, out must cover the exact same bytes or be disjoint.
// The two read-only inputs may overlap each other.
void swiglu(tensor_t out, tensor_t gate, tensor_t up);
void swiglu_packed(tensor_t out, tensor_t gate_up);
}
