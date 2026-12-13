#pragma once

#include "runtime_api.hpp"

namespace wginfer::device {

// Snapshot of the work already submitted to a stream on the current device.
class CompletionEvent {
public:
    CompletionEvent(const WginferRuntimeAPI *api, wginferStream_t stream);
    ~CompletionEvent() noexcept;
    CompletionEvent(const CompletionEvent &) = delete;
    CompletionEvent &operator=(const CompletionEvent &) = delete;

    bool query() const;
    // Block the host until the recorded work completes.
    void synchronize() const;
    // Reuse the native event on its device. Previously enqueued waits keep
    // their original snapshot. The owner must serialize new records and waits.
    void record(wginferStream_t stream);
    // Order later work on a stream of the event's device after the snapshot.
    // A null stream selects that device's default stream.
    void wait(wginferStream_t stream) const;

private:
    const WginferRuntimeAPI *_api;
    int _device_id;
    wginferEvent_t _event;
};

} // namespace wginfer::device
