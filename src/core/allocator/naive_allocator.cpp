#include "naive_allocator.hpp"

#include <new>

namespace wginfer::core::allocators {

namespace {
// Allocation and last-view destruction may run with a different device selected.
class ScopedDevice {
public:
    ScopedDevice(const WginferRuntimeAPI *api, int device)
        : _api(api), _previous(api->get_device()), _changed(_previous != device) {
        if (_changed) {
            _api->set_device(device);
        }
    }

    ~ScopedDevice() {
        if (_changed && _previous >= 0) {
            _api->set_device(_previous);
        }
    }

private:
    const WginferRuntimeAPI *_api;
    int _previous;
    bool _changed;
};
} // namespace

std::byte *NaiveAllocator::allocate(size_t size) {
    ScopedDevice scope(_api, _device_id);
    auto *memory = isHost() ? _api->malloc_host(size) : _api->malloc_device(size);
    if (memory == nullptr && size != 0) {
        throw std::bad_alloc();
    }
    return static_cast<std::byte *>(memory);
}

void NaiveAllocator::release(std::byte *memory) {
    ScopedDevice scope(_api, _device_id);
    if (isHost()) {
        _api->free_host(memory);
    } else {
        _api->free_device(memory);
    }
}

} // namespace wginfer::core::allocators
