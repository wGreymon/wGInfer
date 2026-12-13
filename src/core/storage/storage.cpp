#include "storage.hpp"

#include "../allocator/allocator.hpp"
#include "../context/context.hpp"

#include <stdexcept>
#include <utility>

namespace wginfer::core {

Storage::Storage(const std::shared_ptr<MemoryAllocator> &allocator, size_t size)
    : _allocator(allocator),
      _memory(size ? _allocator->allocate(size) : nullptr),
      _size(size),
      _device_type(allocator->deviceType()),
      _device_id(allocator->deviceId()),
      _is_host(allocator->isHost()) {}

Storage::Storage(
    std::byte *memory,
    size_t size,
    wginferDeviceType_t device_type,
    int device_id,
    std::function<void()> external_deleter)
    : _memory(memory),
      _size(size),
      _device_type(device_type),
      _device_id(device_type == WGINFER_DEVICE_CPU ? 0 : device_id),
      _is_host(device_type == WGINFER_DEVICE_CPU),
      _external_deleter(std::move(external_deleter)) {}

storage_t Storage::fromExternal(
    std::byte *memory,
    size_t size,
    wginferDeviceType_t device_type,
    int device_id,
    std::function<void()> deleter) {
    if (memory == nullptr && size > 0) {
        throw std::invalid_argument("External storage pointer must not be null for non-empty size");
    }
    return storage_t(new Storage(memory, size, device_type, device_id, std::move(deleter)));
}

Storage::~Storage() {
    if (_allocator && _memory) {
        _allocator->release(_memory);
    } else if (_external_deleter) {
        try {
            _external_deleter();
        } catch (...) {
        }
    }
}

std::byte *Storage::memory() const {
    return _memory;
}

size_t Storage::size() const {
    return _size;
}

wginferDeviceType_t Storage::deviceType() const {
    return _device_type;
}

int Storage::deviceId() const {
    return _device_id;
}

bool Storage::isHost() const {
    return _is_host;
}

storage_t Storage::allocateLike(size_t bytes) const {
    if (_allocator) {
        return storage_t(new Storage(_allocator, bytes));
    }
    if (_device_type == WGINFER_DEVICE_CPU && core::context().runtime().deviceType() != WGINFER_DEVICE_CPU) {
        return core::context().runtime().allocateHostStorage(bytes);
    }
    core::context().setDevice(_device_type, _device_id);
    return core::context().runtime().allocateDeviceStorage(bytes);
}

} // namespace wginfer::core
