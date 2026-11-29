#pragma once

#include "../../tensor/tensor.hpp"

namespace wginfer::ops {
void rearrange(tensor_t out, tensor_t in);
// Copy logical elements into a contiguous destination on the same device.
// All uses of workspace-backed tensors must be ordered on their borrow stream.
void rearrange(Tensor &out, const Tensor &in, wginferStream_t stream);
}
