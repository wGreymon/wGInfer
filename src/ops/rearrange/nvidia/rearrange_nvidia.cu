#include "rearrange_nvidia.cuh"

#include "../../../utils/gpu_utils.hpp"
#include "../../../device/scoped_device.hpp"

#include <algorithm>
#include <cstdint>

namespace wginfer::ops::nvidia {
namespace {

template <typename T>
__global__ void gather(T *out, const T *in, size_t count, const detail::CopyLayout layout) {
    const size_t step = static_cast<size_t>(blockDim.x) * gridDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += step) {
        size_t offset = i % layout.run;
        size_t run_index = i / layout.run;
        for (size_t axis = 0; axis < layout.rank; ++axis) {
            const auto dim = layout.axes[axis];
            offset += (run_index % dim.extent) * dim.stride;
            run_index /= dim.extent;
        }
        out[i] = in[offset];
    }
}

template <typename T>
void launch(Tensor &out, const Tensor &in, const detail::CopyLayout &layout, cudaStream_t stream) {
    constexpr int threads = 256;
    const size_t blocks = std::min<size_t>(1 + (in.numel() - 1) / threads, 65535);
    gather<<<blocks, threads, 0, stream>>>(reinterpret_cast<T *>(out.data()),
        reinterpret_cast<const T *>(in.data()), in.numel(), layout);
}

} // namespace

void rearrange(Tensor &out, const Tensor &in, const detail::CopyLayout &layout, wginferStream_t stream) {
    device::ScopedDevice scope(device::getRuntimeAPI(WGINFER_DEVICE_NVIDIA), in.deviceId());
    const auto cuda_stream = reinterpret_cast<cudaStream_t>(stream);
    if (layout.rank == 0) {
        CUDA_CHECK(cudaMemcpyAsync(out.data(), in.data(), in.numel() * in.elementSize(),
                                   cudaMemcpyDeviceToDevice, cuda_stream));
        return;
    }
    // Kernel parameters own a snapshot of the strides until this launch completes.
    switch (in.elementSize()) {
    case 1: launch<uint8_t>(out, in, layout, cuda_stream); break;
    case 2: launch<uint16_t>(out, in, layout, cuda_stream); break;
    case 4: launch<uint32_t>(out, in, layout, cuda_stream); break;
    case 8: launch<uint64_t>(out, in, layout, cuda_stream); break;
    default: EXCEPTION_UNSUPPORTED_DATATYPE(in.dtype());
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace wginfer::ops::nvidia
