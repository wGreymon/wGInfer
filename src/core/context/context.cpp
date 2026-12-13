#include "context.hpp"
#include "../../utils.hpp"
#include <thread>

namespace wginfer::core {

Context::Context() {
    // All device types, put CPU at the end
    std::vector<wginferDeviceType_t> device_typs;
    for (int i = 1; i < WGINFER_DEVICE_TYPE_COUNT; i++) {
        device_typs.push_back(static_cast<wginferDeviceType_t>(i));
    }
    device_typs.push_back(WGINFER_DEVICE_CPU);

    // Create runtimes for each device type.
    // Activate the first available device. If no other device is available, activate CPU runtime.
    for (auto device_type : device_typs) {
        const WginferRuntimeAPI *api_ = wginfer::device::getRuntimeAPI(device_type);
        int device_count = api_->get_device_count();
        std::vector<Runtime *> runtimes_(device_count);
        for (int device_id = 0; device_id < device_count; device_id++) {
            if (_current_runtime == nullptr) {
                auto runtime = new Runtime(device_type, device_id);
                runtimes_[device_id] = runtime;
                _current_runtime = runtime;
            }
        }
        _runtime_map[device_type] = runtimes_;
    }
}

Context::~Context() {
    Runtime *current = _current_runtime;
    _current_runtime = nullptr;
    delete current;

    for (auto &[device_type, runtimes] : _runtime_map) {
        (void)device_type;
        for (auto *&runtime : runtimes) {
            if (runtime != nullptr && runtime != current) {
                runtime->_activate();
                delete runtime;
            }
            runtime = nullptr;
        }
        runtimes.clear();
    }
    _runtime_map.clear();
}

// runtime由context管理、创建
void Context::setDevice(wginferDeviceType_t device_type, int device_id) {
    // If doest not match the current runtime.
    if (_current_runtime == nullptr || _current_runtime->deviceType() != device_type || _current_runtime->deviceId() != device_id) {
        auto it = _runtime_map.find(device_type);
        CHECK_ARGUMENT(it != _runtime_map.end(), "invalid device type");
        auto &runtimes = it->second;
        CHECK_ARGUMENT((size_t)device_id < runtimes.size() && device_id >= 0, "invalid device id");
        if (_current_runtime != nullptr) {
            _current_runtime->_deactivate();
        }
        if (runtimes[device_id] == nullptr) {
            runtimes[device_id] = new Runtime(device_type, device_id);
        } else {
            runtimes[device_id]->_activate();
        }
        _current_runtime = runtimes[device_id];
    }
}

Runtime &Context::runtime() {
    ASSERT(_current_runtime != nullptr, "No runtime is activated, please call setDevice() first.");
    return *_current_runtime;
}

// Global API to get thread-local context.
Context &context() {
    thread_local Context thread_context;
    return thread_context;
}

} // namespace wginfer::core
