#pragma once
#include "wginfer.h"

#include "../core.hpp"

#include <functional>
#include <memory>

namespace wginfer::core {

class Storage {
private:
    std::shared_ptr<MemoryAllocator> _allocator;
    std::byte *_memory;
    size_t _size;
    wginferDeviceType_t _device_type;
    int _device_id;
    bool _is_host;
    std::function<void()> _external_deleter;

    Storage(const std::shared_ptr<MemoryAllocator> &allocator, size_t size);
    Storage(
        std::byte *memory,
        size_t size,
        wginferDeviceType_t device_type,
        int device_id,
        std::function<void()> external_deleter);

public:
    friend class Runtime;
    static storage_t fromExternal(
        std::byte *memory,
        size_t size,
        wginferDeviceType_t device_type,
        int device_id,
        std::function<void()> deleter);

    ~Storage();
    Storage(const Storage &) = delete;
    Storage &operator=(const Storage &) = delete;

    std::byte *memory() const;
    size_t size() const;
    wginferDeviceType_t deviceType() const;
    int deviceId() const;
    bool isHost() const;
    // Independent allocation on the same device and allocator.
    storage_t allocateLike(size_t bytes) const;
};

} // namespace wginfer::core
