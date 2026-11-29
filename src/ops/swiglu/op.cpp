#include "op.hpp"
#include "../elementwise.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../utils.hpp"

#include "cpu/swiglu_cpu.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/swiglu_nvidia.cuh"
#endif
#ifdef ENABLE_METAX_API
#include "metax/swiglu_metax.hpp"
#endif

namespace wginfer::ops {
void swiglu(tensor_t out, tensor_t gate, tensor_t up) {
    CHECK_SAME_DEVICE(out, gate, up);
    CHECK_SAME_SHAPE(out->shape(), gate->shape(), up->shape());
    CHECK_SAME_DTYPE(out->dtype(), gate->dtype(), up->dtype());
    CHECK_ARGUMENT(out->ndim() == 2, "out must be a 2D tensor");
    ASSERT(out->isContiguous() && gate->isContiguous() && up->isContiguous(), "out, gate and up must be contiguous");

    const size_t numel = out->numel();
    if (numel == 0) {
        const auto dtype = out->dtype();
        if (dtype != WGINFER_DTYPE_F32 && dtype != WGINFER_DTYPE_F16 && dtype != WGINFER_DTYPE_BF16) {
            EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
        }
        return;
    }

    CHECK_ARGUMENT(!detail::hasPartialOutputOverlap(*out, *gate, *up), "SwiGLU output partially overlaps an input");

    wginfer::core::context().setDevice(out->deviceType(), out->deviceId());
    switch(out->deviceType()) {
    case WGINFER_DEVICE_CPU:
        return cpu::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#ifdef ENABLE_NVIDIA_API
    case WGINFER_DEVICE_NVIDIA:
        return nvidia::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#endif
#ifdef ENABLE_METAX_API
    case WGINFER_DEVICE_METAX:
        return metax::swiglu(out->data(), gate->data(), up->data(), out->dtype(), numel);
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
    }
}
} // namespace wginfer::ops
