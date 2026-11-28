#pragma once

#include "runtime_api.hpp"

#include <map>
#include <stdexcept>

namespace wginfer::device {

// BLAS handles have thread-local mutable state and belong to their creation device.
template <wginferDeviceType_t Backend, typename Handle, typename Stream,
          auto Create, auto BindStream, auto Destroy>
class BlasHandle {
public:
    static BlasHandle &onDevice(int device_id) {
        const auto *api = getRuntimeAPI(Backend);
        if (api->get_device() != device_id) {
            api->set_device(device_id);
            if (api->get_device() != device_id) {
                throw std::runtime_error("Could not select the BLAS device");
            }
        }
        static thread_local std::map<int, BlasHandle> handles;
        return handles.try_emplace(device_id, device_id).first->second;
    }

    explicit BlasHandle(int device_id) : _device_id(device_id) {}
    BlasHandle(const BlasHandle &) = delete;
    BlasHandle &operator=(const BlasHandle &) = delete;

    Handle forStream(Stream stream) {
        if (!_handle) {
            Handle handle = nullptr;
            if (Create(&handle) != 0) {
                return nullptr;
            }
            _handle = handle;
        }
        if (_stream != stream) {
            if (BindStream(_handle, stream) != 0) {
                return nullptr;
            }
            _stream = stream;
        }
        return _handle;
    }

    ~BlasHandle() {
        if (_handle) {
            const auto *api = getRuntimeAPI(Backend);
            const int previous = api->get_device();
            if (previous != _device_id) {
                api->set_device(_device_id);
            }
            Destroy(_handle);
            if (previous >= 0 && previous != _device_id) {
                api->set_device(previous);
            }
        }
    }

private:
    int _device_id;
    Handle _handle = nullptr;
    Stream _stream = nullptr;
};

} // namespace wginfer::device
