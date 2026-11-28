#pragma once
#include "wginfer.h"

#include "../core.hpp"

#include <memory>

namespace wginfer::core {

class Storage {
private:
    std::shared_ptr<MemoryAllocator> _allocator;
    std::byte *_memory;
    size_t _size;
    Storage(const std::shared_ptr<MemoryAllocator> &allocator, size_t size);

public:
    friend class Runtime;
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
