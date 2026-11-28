#include "runtime_api.hpp"

namespace wginfer::device {

int getDeviceCount() {
    return 0;
}

void setDevice(int) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

void deviceSynchronize() {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

wginferStream_t createStream() {
    EXCEPTION_UNSUPPORTED_DEVICE;
    return nullptr;
}

void destroyStream(wginferStream_t stream) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}
void streamSynchronize(wginferStream_t stream) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

void *mallocDevice(size_t size) {
    EXCEPTION_UNSUPPORTED_DEVICE;
    return nullptr;
}

void freeDevice(void *ptr) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

void *mallocHost(size_t size) {
    EXCEPTION_UNSUPPORTED_DEVICE;
    return nullptr;
}

void freeHost(void *ptr) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

void memcpySync(void *dst, const void *src, size_t size, wginferMemcpyKind_t kind) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

void memcpyAsync(void *dst, const void *src, size_t size, wginferMemcpyKind_t kind, wginferStream_t stream) {
    EXCEPTION_UNSUPPORTED_DEVICE;
}

static const WginferRuntimeAPI NOOP_RUNTIME_API = {
    &getDeviceCount,
    &setDevice,
    &deviceSynchronize,
    &createStream,
    &destroyStream,
    &streamSynchronize,
    &mallocDevice,
    &freeDevice,
    &mallocHost,
    &freeHost,
    &memcpySync,
    &memcpyAsync,
    []() -> int { EXCEPTION_UNSUPPORTED_DEVICE; },
    []() -> wginferEvent_t { EXCEPTION_UNSUPPORTED_DEVICE; },
    [](wginferEvent_t, wginferStream_t) { EXCEPTION_UNSUPPORTED_DEVICE; },
    [](wginferEvent_t) -> bool { EXCEPTION_UNSUPPORTED_DEVICE; },
    [](wginferStream_t, wginferEvent_t) { EXCEPTION_UNSUPPORTED_DEVICE; },
    [](wginferEvent_t) { EXCEPTION_UNSUPPORTED_DEVICE; },
    [](wginferEvent_t) { EXCEPTION_UNSUPPORTED_DEVICE; },
};

const WginferRuntimeAPI *getUnsupportedRuntimeAPI() {
    return &NOOP_RUNTIME_API;
}

// Public entry point used by external callers (for example, when Context creates a Runtime).
const WginferRuntimeAPI *getRuntimeAPI(wginferDeviceType_t device_type) {
    switch (device_type) {
    case WGINFER_DEVICE_CPU:
        return wginfer::device::cpu::getRuntimeAPI();
    case WGINFER_DEVICE_NVIDIA:
#ifdef ENABLE_NVIDIA_API
        return wginfer::device::nvidia::getRuntimeAPI();
#else
        return getUnsupportedRuntimeAPI();
#endif
    case WGINFER_DEVICE_METAX:
#ifdef ENABLE_METAX_API
        return wginfer::device::metax::getRuntimeAPI();
#else
        return getUnsupportedRuntimeAPI();
#endif
    default:
        EXCEPTION_UNSUPPORTED_DEVICE;
        return nullptr;
    }
}
} // namespace wginfer::device
