#include "op.hpp"
#include "../elementwise.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../utils.hpp"

#include "cpu/add_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/add_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/add_metax.hpp"
#endif

namespace wginfer::ops {

void add(tensor_t c, tensor_t a, tensor_t b) {
    add(c, a, b, nullptr);
}

void add(const tensor_t &c, const tensor_t &a, const tensor_t &b, wginferStream_t stream) {
    CHECK_SAME_DEVICE(c, a, b);
    // Only support contiguous inputs with same shape for now.
    CHECK_SAME_SHAPE(c->shape(), a->shape(), b->shape());
    CHECK_SAME_DTYPE(c->dtype(), a->dtype(), b->dtype());
    ASSERT(c->isContiguous() && a->isContiguous() && b->isContiguous(), "Add: all tensors must be contiguous.");
    CHECK_ARGUMENT(!detail::hasPartialOutputOverlap(*c, *a, *b), "Add output partially overlaps an input");

    // always support cpu calculation
    if (c->deviceType() == WGINFER_DEVICE_CPU) {
        return cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
    }

    wginfer::core::context().setDevice(c->deviceType(), c->deviceId());

    switch (c->deviceType()) {
    case WGINFER_DEVICE_CPU:
        return cpu::add(c->data(), a->data(), b->data(), c->dtype(), c->numel());
#ifdef ENABLE_NVIDIA_API
    case WGINFER_DEVICE_NVIDIA:
        return nvidia::add(c->data(), a->data(), b->data(), c->dtype(), c->numel(), stream);
#endif
#ifdef ENABLE_METAX_API
    case WGINFER_DEVICE_METAX:
        return metax::add(c->data(), a->data(), b->data(), c->dtype(), c->numel(), stream);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}

} // namespace wginfer::ops
