#include "tensor/tensor.hpp"

#include <cstdio>

static bool checkBuffer(wginfer::TensorBuffer &buffer, wginferDeviceType_t device) {
    wginfer::core::context().setDevice(device, 0);
    const auto full = buffer.get({4, 3}, WGINFER_DTYPE_F32, device);
    if (full->deviceType() != device) {
        std::fputs("Scratch storage belongs to the wrong device\n", stderr);
        return false;
    }
    const auto small = buffer.get({1, 3}, WGINFER_DTYPE_F32, device);
    if (small->data() != full->data() || full->shape() != std::vector<size_t>{4, 3} ||
        small->shape() != std::vector<size_t>{1, 3} || small != buffer.get({1, 3}, WGINFER_DTYPE_F32, device)) {
        std::fputs("Shrinking a scratch tensor lost its storage or its shape\n", stderr);
        return false;
    }
    const auto empty = buffer.get({0}, WGINFER_DTYPE_F32, device);
    const auto refilled = buffer.get({2, 3, 4}, WGINFER_DTYPE_BF16, device);
    if (empty->numel() != 0 || refilled->data() != full->data() ||
        refilled->dtype() != WGINFER_DTYPE_BF16 || refilled->strides() != std::vector<ptrdiff_t>{12, 4, 1}) {
        std::fputs("Reusing scratch capacity after an empty shape produced the wrong view\n", stderr);
        return false;
    }
    const auto grown = buffer.get({13}, WGINFER_DTYPE_F32, device);
    if (grown->data() == full->data() || grown->numel() != 13 || small->data() != full->data()) {
        std::fputs("Growing a scratch tensor did not preserve its live views\n", stderr);
        return false;
    }
    return true;
}

int main() {
    wginfer::TensorBuffer buffer;
    for (const auto device : {WGINFER_DEVICE_CPU, WGINFER_DEVICE_NVIDIA, WGINFER_DEVICE_METAX}) {
        if (wginfer::device::getRuntimeAPI(device)->get_device_count() > 0 && !checkBuffer(buffer, device)) {
            return 1;
        }
    }
}
