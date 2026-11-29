#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer::ops {

// For each contiguous input, c must cover the exact same bytes or be disjoint.
// The two read-only inputs may overlap each other.
void add(tensor_t c, tensor_t a, tensor_t b);
// The caller keeps the tensors and their device's stream alive until completion.
void add(const tensor_t &c, const tensor_t &a, const tensor_t &b, wginferStream_t stream);

} //end of ops
