#include "runtime.hpp"

#include "../../device/runtime_api.hpp"
#include "../allocator/naive_allocator.hpp"
#include "../storage/storage.hpp"

namespace wginfer::core {

Runtime::Runtime(wginferDeviceType_t device_type, int device_id)
    : _device_type(device_type), _device_id(device_id), _is_active(false) {
    _api = wginfer::device::getRuntimeAPI(_device_type);
    _device_allocator = std::make_shared<allocators::NaiveAllocator>(device_type, device_id, AllocationKind::Device);
    _host_allocator = std::make_shared<allocators::NaiveAllocator>(device_type, device_id, AllocationKind::Host);
    _activate();
    _stream = _api->create_stream();
}

Runtime::~Runtime() {
    if (!_is_active) {
        std::cerr << "Mallicious destruction of inactive runtime." << std::endl;
    }
    _api->destroy_stream(_stream);
    _api = nullptr;
}

void Runtime::_activate() {
    _api->set_device(_device_id);
    _is_active = true;
}

void Runtime::_deactivate() {
    _is_active = false;
}

bool Runtime::isActive() const {
    return _is_active;
}

wginferDeviceType_t Runtime::deviceType() const {
    return _device_type;
}

int Runtime::deviceId() const {
    return _device_id;
}

const WginferRuntimeAPI *Runtime::api() const {
    return _api;
}

// 存储实例Storage在runtime中创建
storage_t Runtime::allocateDeviceStorage(size_t size) {
    return storage_t(new Storage(_device_allocator, size));
}

storage_t Runtime::allocateHostStorage(size_t size) {
    return storage_t(new Storage(_host_allocator, size));
}

wginferStream_t Runtime::stream() const {
    return _stream;
}

void Runtime::synchronize() const {
    _api->stream_synchronize(_stream);
}

} // namespace wginfer::core
