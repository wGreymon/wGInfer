#pragma once

#include "../tensor/tensor.hpp"

#include <cstdint>

namespace wginfer::ops::detail {

// All three tensors must be contiguous, equally sized, and on the same device.
inline bool hasPartialOutputOverlap(const Tensor &out, const Tensor &lhs, const Tensor &rhs) {
    if (out.numel() == 0) {
        return false;
    }
    const size_t bytes = out.numel() * out.elementSize();
    const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
    const auto partiallyOverlaps = [dst, bytes](const Tensor &input) {
        const auto src = reinterpret_cast<std::uintptr_t>(input.data());
        const auto distance = src < dst ? dst - src : src - dst;
        return distance != 0 && distance < bytes;
    };
    return partiallyOverlaps(lhs) || partiallyOverlaps(rhs);
}

} // namespace wginfer::ops::detail
