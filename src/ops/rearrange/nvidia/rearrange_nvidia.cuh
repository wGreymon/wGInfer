#pragma once

#include "../layout.hpp"

namespace wginfer::ops::nvidia {
void rearrange(Tensor &out, const Tensor &in, const detail::CopyLayout &layout, wginferStream_t stream);
}
