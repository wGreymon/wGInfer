#include "naive_allocator.hpp"

#include "../../device/scoped_device.hpp"

#include <new>

namespace wginfer::core::allocators {

std::byte *NaiveAllocator::allocate(size_t size) {
    device::ScopedDevice scope(_api, _device_id);
    auto *memory = isHost() ? _api->malloc_host(size) : _api->malloc_device(size);
    if (memory == nullptr && size != 0) {
        throw std::bad_alloc();
    }
    return static_cast<std::byte *>(memory);
}

void NaiveAllocator::release(std::byte *memory) {
    device::ScopedDevice scope(_api, _device_id);
    if (isHost()) {
        _api->free_host(memory);
    } else {
        _api->free_device(memory);
    }
}

} // namespace wginfer::core::allocators
