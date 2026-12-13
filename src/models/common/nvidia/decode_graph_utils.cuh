#pragma once

#if defined(ENABLE_NVIDIA_API)

#include "../../../tensor/tensor.hpp"

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace wginfer::models::nvidia {

inline constexpr size_t kMaxDecodeSplits = 128;

inline bool cuda_graph_disabled() {
    const char *disable = std::getenv("WGINFER_DISABLE_CUDA_GRAPH");
    return disable && std::strcmp(disable, "1") == 0;
}

class CaptureGuard {
public:
    explicit CaptureGuard(cudaStream_t stream) : _stream(stream), _active(true) {}
    CaptureGuard(const CaptureGuard &) = delete;
    CaptureGuard &operator=(const CaptureGuard &) = delete;

    void disarm() { _active = false; }

    ~CaptureGuard() {
        if (_active) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(_stream, &discarded);
            if (discarded) {
                cudaGraphDestroy(discarded);
            }
        }
    }

private:
    cudaStream_t _stream;
    bool _active;
};

inline bool valid_tensor_1d(const Tensor *t, int device_id, wginferDataType_t dtype, size_t d0) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 1 && t->shape()[0] == d0;
}

inline bool valid_tensor_1d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0) {
    return valid_tensor_1d(t.get(), device_id, dtype, d0);
}

inline bool valid_tensor_2d(const Tensor *t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 2 &&
           t->shape()[0] == d0 && t->shape()[1] == d1;
}

inline bool valid_tensor_2d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1) {
    return valid_tensor_2d(t.get(), device_id, dtype, d0, d1);
}

inline bool valid_tensor_3d(const Tensor *t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1, size_t d2) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 3 &&
           t->shape()[0] == d0 && t->shape()[1] == d1 && t->shape()[2] == d2;
}

inline bool valid_tensor_3d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1, size_t d2) {
    return valid_tensor_3d(t.get(), device_id, dtype, d0, d1, d2);
}

inline uint64_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

} // namespace wginfer::models::nvidia

#endif // ENABLE_NVIDIA_API
