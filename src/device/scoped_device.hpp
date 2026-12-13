#pragma once

#include "runtime_api.hpp"

namespace wginfer::device {

class ScopedDevice {
public:
    ScopedDevice(const WginferRuntimeAPI *api, int device)
        : _api(api), _previous(api->get_device()), _changed(_previous != device) {
        if (_changed) {
            _api->set_device(device);
        }
    }

    ScopedDevice(const ScopedDevice &) = delete;
    ScopedDevice &operator=(const ScopedDevice &) = delete;

    ~ScopedDevice() noexcept {
        if (_changed && _previous >= 0) {
            try {
                _api->set_device(_previous);
            } catch (...) {
            }
        }
    }

private:
    const WginferRuntimeAPI *_api;
    int _previous;
    bool _changed;
};

} // namespace wginfer::device
