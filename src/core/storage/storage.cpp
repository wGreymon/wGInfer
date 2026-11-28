#include "storage.hpp"

#include "../allocator/allocator.hpp"

namespace wginfer::core {
    
Storage::Storage(const std::shared_ptr<MemoryAllocator> &allocator, size_t size)
    : _allocator(allocator), _memory(size ? _allocator->allocate(size) : nullptr), _size(size) {}

Storage::~Storage() {
    if (_memory) {
        _allocator->release(_memory);
    }
}

std::byte *Storage::memory() const {
    return _memory;
}

size_t Storage::size() const {
    return _size;
}

wginferDeviceType_t Storage::deviceType() const {
    return _allocator->deviceType();
}

int Storage::deviceId() const {
    return _allocator->deviceId();
}

bool Storage::isHost() const {
    return _allocator->isHost();
}

storage_t Storage::allocateLike(size_t bytes) const {
    return storage_t(new Storage(_allocator, bytes));
}

} // namespace wginfer::core
