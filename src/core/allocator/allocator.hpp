#pragma once

#include "../../device/runtime_api.hpp"

namespace wginfer::core {

enum class AllocationKind { Device, Host };

class MemoryAllocator {
protected:
    const WginferRuntimeAPI *_api;
    wginferDeviceType_t _device_type;
    int _device_id;
    AllocationKind _kind;

    MemoryAllocator(wginferDeviceType_t device_type, int device_id, AllocationKind kind)
        : _api(device::getRuntimeAPI(device_type)), _device_type(device_type), _device_id(device_id), _kind(kind) {}

public:
    virtual ~MemoryAllocator() = default;
    virtual std::byte *allocate(size_t size) = 0;
    virtual void release(std::byte *memory) = 0;

    bool isHost() const { return _kind == AllocationKind::Host; }
    wginferDeviceType_t deviceType() const { return isHost() ? WGINFER_DEVICE_CPU : _device_type; }
    int deviceId() const { return isHost() ? 0 : _device_id; }
};

} // namespace wginfer::core
