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

void swiglu_packed(tensor_t out, tensor_t gate_up) {
    CHECK_SAME_DEVICE(out, gate_up);
    CHECK_SAME_DTYPE(out->dtype(), gate_up->dtype());
    CHECK_ARGUMENT(out->ndim() == 2 && gate_up->ndim() == 2, "out and gate_up must be 2D tensors");
    const size_t rows = out->shape()[0];
    const size_t di = out->shape()[1];
    CHECK_ARGUMENT(gate_up->shape()[0] == rows && gate_up->shape()[1] == 2 * di,
                   "gate_up must have shape [rows, 2 * di]");
    ASSERT(out->isContiguous() && gate_up->isContiguous(), "out and gate_up must be contiguous");

    if (out->numel() == 0) {
        const auto dtype = out->dtype();
        if (dtype != WGINFER_DTYPE_F32 && dtype != WGINFER_DTYPE_F16 && dtype != WGINFER_DTYPE_BF16) {
            EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
        }
        return;
    }

    const auto dst_start = reinterpret_cast<std::uintptr_t>(out->data());
    const auto dst_end = dst_start + out->numel() * out->elementSize();
    const auto src_start = reinterpret_cast<std::uintptr_t>(gate_up->data());
    const auto src_end = src_start + gate_up->numel() * gate_up->elementSize();
    CHECK_ARGUMENT(dst_end <= src_start || src_end <= dst_start, "SwiGLU output overlaps gate_up");

    wginfer::core::context().setDevice(out->deviceType(), out->deviceId());
#ifdef ENABLE_NVIDIA_API
    if (out->deviceType() == WGINFER_DEVICE_NVIDIA) {
        return nvidia::swiglu_packed(out->data(), gate_up->data(), out->dtype(), rows, di);
    }
#endif
    auto gate = gate_up->slice(1, 0, di)->contiguous();
    auto up = gate_up->slice(1, di, 2 * di)->contiguous();
    swiglu(out, gate, up);
}
} // namespace wginfer::ops
