#pragma once

#include "../core.hpp"
#include "wginfer.h"

namespace wginfer::core {

// One fixed-capacity device buffer. All accesses in a borrow must be ordered
// on its stream. Keep that stream valid until the last borrowed view is gone.
// For a per-thread stream, release that view on the submitting thread.
class StorageWorkspace {
public:
    StorageWorkspace(Runtime &runtime, size_t capacity);
    StorageWorkspace(const StorageWorkspace &) = delete;
    StorageWorkspace &operator=(const StorageWorkspace &) = delete;

    size_t capacity() const; // bytes
    storage_t acquire(wginferStream_t stream = nullptr);

private:
    struct State;
    struct Borrow;
    std::shared_ptr<State> _state;
};

} // namespace wginfer::core
