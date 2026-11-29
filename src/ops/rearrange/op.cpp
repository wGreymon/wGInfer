#include "op.hpp"
#include "layout.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/rearrange_nvidia.cuh"
#endif

#include <cstring>

namespace wginfer::ops {
namespace {

bool overlaps(const Tensor &out, const Tensor &in, const detail::CopyLayout &layout) {
    const size_t element = in.elementSize();
    const auto dst = reinterpret_cast<std::uintptr_t>(out.data());
    const auto src = reinterpret_cast<std::uintptr_t>(in.data());
    const auto dst_end = dst + in.numel() * element;
    if (dst_end <= src || src + layout.span * element <= dst) {
        return false;
    }
    // A slice may have gaps. A destination entirely within one is disjoint.
    const size_t runs = in.numel() / layout.run;
    for (size_t i = 0; i < runs; ++i) {
        const auto start = src + layout.sourceOffset(i) * element;
        if (start < dst_end && dst < start + layout.run * element) {
            return true;
        }
    }
    return false;
}

} // namespace

void rearrange(tensor_t out, tensor_t in) {
    rearrange(*out, *in, nullptr);
}

void rearrange(Tensor &out, const Tensor &in, wginferStream_t stream) {
    CHECK_ARGUMENT(out.deviceType() == in.deviceType() && out.deviceId() == in.deviceId(),
                   "rearrange requires tensors on the same device");
    CHECK_SAME_SHAPE(out.shape(), in.shape());
    CHECK_SAME_DTYPE(out.dtype(), in.dtype());
    CHECK_ARGUMENT(out.isContiguous(), "rearrange destination must be contiguous");
    if (in.numel() == 0 || (out.data() == in.data() && in.isContiguous())) {
        return;
    }

    const detail::CopyLayout layout(in);
    CHECK_ARGUMENT(!overlaps(out, in, layout), "rearrange source and destination overlap");
    if (in.deviceType() == WGINFER_DEVICE_CPU) {
        const size_t element = in.elementSize();
        const size_t run_bytes = layout.run * element;
        for (size_t i = 0; i < in.numel() / layout.run; ++i) {
            std::memcpy(out.data() + i * run_bytes, in.data() + layout.sourceOffset(i) * element, run_bytes);
        }
        return;
    }
#ifdef ENABLE_NVIDIA_API
    if (in.deviceType() == WGINFER_DEVICE_NVIDIA) {
        return nvidia::rearrange(out, in, layout, stream);
    }
#endif
    EXCEPTION_UNSUPPORTED_DEVICE;
}

} // namespace wginfer::ops
