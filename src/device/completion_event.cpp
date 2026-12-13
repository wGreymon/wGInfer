#include "completion_event.hpp"
#include "scoped_device.hpp"

namespace wginfer::device {

CompletionEvent::CompletionEvent(const WginferRuntimeAPI *api, wginferStream_t stream)
    : _api(api), _device_id(api->get_device()) {
    if (_device_id < 0) {
        throw std::runtime_error("Could not determine the recording device");
    }
    _event = _api->create_event();
    try {
        _api->record_event(_event, stream);
    } catch (...) {
        _api->destroy_event(_event);
        throw;
    }
}

CompletionEvent::~CompletionEvent() noexcept {
    try {
        ScopedDevice scope(_api, _device_id);
        _api->destroy_event(_event);
    } catch (...) {
    }
}

bool CompletionEvent::query() const {
    ScopedDevice scope(_api, _device_id);
    return _api->query_event(_event);
}

void CompletionEvent::synchronize() const {
    ScopedDevice scope(_api, _device_id);
    _api->synchronize_event(_event);
}

void CompletionEvent::record(wginferStream_t stream) {
    ScopedDevice scope(_api, _device_id);
    _api->record_event(_event, stream);
}

void CompletionEvent::wait(wginferStream_t stream) const {
    ScopedDevice scope(_api, _device_id);
    _api->stream_wait_event(stream, _event);
}

} // namespace wginfer::device
