#pragma once

#include "../../tensor/tensor.hpp"

#include <limits>

namespace wginfer::ops::detail {

// Non-singleton axes, innermost first. A representable element count has
// fewer than size_t::digits axes of extent >= 2, independent of tensor rank.
struct CopyLayout {
    struct Axis {
        size_t extent;
        size_t stride;
    };
    Axis axes[std::numeric_limits<size_t>::digits]{};
    size_t rank = 0;
    size_t run = 1; // adjacent trailing elements copied together
    size_t span = 1; // elements from the first through the last source address

    explicit CopyLayout(const Tensor &input) {
        for (size_t i = input.ndim(); i > 0; --i) {
            const size_t extent = input.shape()[i - 1];
            if (extent == 1) {
                continue;
            }
            const size_t stride = static_cast<size_t>(input.strides()[i - 1]);
            span += (extent - 1) * stride;
            if (rank == 0 && stride == run) {
                run *= extent;
            } else if (rank && stride == axes[rank - 1].stride * axes[rank - 1].extent) {
                axes[rank - 1].extent *= extent;
            } else {
                axes[rank++] = {extent, stride};
            }
        }
    }

    size_t sourceOffset(size_t run_index) const {
        size_t offset = 0;
        for (size_t i = 0; i < rank; ++i) {
            offset += (run_index % axes[i].extent) * axes[i].stride;
            run_index /= axes[i].extent;
        }
        return offset;
    }
};

} // namespace wginfer::ops::detail
