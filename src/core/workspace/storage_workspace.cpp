#include "storage_workspace.hpp"

#include "../../device/completion_event.hpp"
#include "../../device/scoped_device.hpp"
#include "../runtime/runtime.hpp"
#include "../storage/storage.hpp"

#include <exception>
#include <mutex>
#include <optional>
#include <utility>

namespace wginfer::core {

struct StorageWorkspace::State {
    State(Runtime &runtime, size_t capacity)
        : storage(runtime.allocateDeviceStorage(capacity)), api(runtime.api()) {}

    storage_t storage;
    const WginferRuntimeAPI *api;
    std::mutex mutex;
    bool borrowed = false;
    std::optional<device::CompletionEvent> last_use;
    std::exception_ptr return_error;
};

struct StorageWorkspace::Borrow {
    Borrow(const std::shared_ptr<State> &state, wginferStream_t stream)
        : state(state), stream(stream) {}

    ~Borrow() {
        std::lock_guard lock(state->mutex);
        try {
            if (state->last_use) {
                state->last_use->record(stream);
            } else if (state->storage->deviceType() != WGINFER_DEVICE_CPU) {
                device::ScopedDevice scope(state->api, state->storage->deviceId());
                state->last_use.emplace(state->api, stream);
            }
        } catch (...) {
            // A failed return cannot establish ordering for another borrower.
            state->return_error = std::current_exception();
        }
        state->borrowed = false;
    }

    std::shared_ptr<State> state;
    wginferStream_t stream;
};

StorageWorkspace::StorageWorkspace(Runtime &runtime, size_t capacity)
    : _state(std::make_shared<State>(runtime, capacity)) {}

size_t StorageWorkspace::capacity() const {
    std::lock_guard lock(_state->mutex);
    return _state->storage->size();
}

storage_t StorageWorkspace::acquire(wginferStream_t stream) {
    return acquireAtLeast(0, stream);
}

storage_t StorageWorkspace::acquireAtLeast(size_t min_bytes, wginferStream_t stream) {
    std::lock_guard lock(_state->mutex);
    if (_state->return_error) {
        std::rethrow_exception(_state->return_error);
    }
    if (_state->borrowed) {
        throw std::logic_error("Workspace storage still has live borrowers");
    }
    storage_t replacement;
    if (min_bytes > _state->storage->size()) {
        replacement = _state->storage->allocateLike(min_bytes);
        if (_state->last_use) {
            _state->last_use->synchronize();
        }
    } else if (_state->last_use) {
        _state->last_use->wait(stream);
    }
    auto borrow = std::make_shared<Borrow>(_state, stream);
    if (replacement) {
        _state->storage = std::move(replacement);
    }
    _state->borrowed = true;
    // Tensor views share the borrow's lifetime while pointing at the same Storage.
    return storage_t(borrow, _state->storage.get());
}

} // namespace wginfer::core
