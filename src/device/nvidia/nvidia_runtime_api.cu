#include "../runtime_api.hpp"
#include "../../utils/gpu_utils.hpp"
#include "wginfer.h"

#include <cuda_runtime.h>
#include <cstdlib>
#include <cstring>

namespace wginfer::device::nvidia {

namespace runtime_api {

int getDeviceCount() {
    int n = 0;
    cudaError_t e = cudaGetDeviceCount(&n);
    if (e == cudaErrorNoDevice || e == cudaErrorInsufficientDriver) {
        return 0;
    }
    if (e != cudaSuccess) {
        return 0;
    }
    return n;
}

void setDevice(int device_id) {
    CUDA_CHECK(cudaSetDevice(device_id));
}

int getDevice() {
    int device_id = -1;
    return cudaGetDevice(&device_id) == cudaSuccess ? device_id : -1;
}

void deviceSynchronize() {
    CUDA_CHECK(cudaDeviceSynchronize());
}

wginferStream_t createStream() {
    cudaStream_t s = nullptr;
    CUDA_CHECK(cudaStreamCreate(&s));
    return (wginferStream_t)s;
}

void destroyStream(wginferStream_t stream) {
    if (stream) {
        cudaStreamDestroy((cudaStream_t)stream);
    }
}

void streamSynchronize(wginferStream_t stream) {
    CUDA_CHECK(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

void *mallocDevice(size_t size) {
    void *p = nullptr;
    const auto status = cudaMalloc(&p, size);
    if (status == cudaErrorMemoryAllocation && cudaPeekAtLastError() == status) {
        // The allocator reports OOM via nullptr. Keep it out of the next kernel's launch check.
        (void)cudaGetLastError();
    }
    return p;
}

void freeDevice(void *ptr) {
    if (ptr) {
        cudaFree(ptr);
    }
}

void *mallocHost(size_t size) {
    void *p = nullptr;
    const auto status = cudaMallocHost(&p, size);
    if (status == cudaErrorMemoryAllocation && cudaPeekAtLastError() == status) {
        // The allocator reports OOM via nullptr. Keep it out of the next kernel's launch check.
        (void)cudaGetLastError();
    }
    return p;
}

void freeHost(void *ptr) {
    if (ptr) {
        cudaFreeHost(ptr);
    }
}

static cudaMemcpyKind toCudaMemcpyKind(wginferMemcpyKind_t kind) {
    switch (kind) {
    case WGINFER_MEMCPY_H2H:
        return cudaMemcpyHostToHost;
    case WGINFER_MEMCPY_H2D:
        return cudaMemcpyHostToDevice;
    case WGINFER_MEMCPY_D2H:
        return cudaMemcpyDeviceToHost;
    case WGINFER_MEMCPY_D2D:
        return cudaMemcpyDeviceToDevice;
    default:
        return cudaMemcpyDefault;
    }
}

static void checkCopyStatus(cudaError_t status) {
    if (status != cudaSuccess && cudaPeekAtLastError() == status) {
        // The copy reports this error to its caller. A later kernel checks its own launch.
        (void)cudaGetLastError();
    }
    CUDA_CHECK(status);
}

void memcpySync(void *dst, const void *src, size_t size, wginferMemcpyKind_t kind) {
    checkCopyStatus(cudaMemcpy(dst, src, size, toCudaMemcpyKind(kind)));
}

void memcpyAsync(void *dst, const void *src, size_t size, wginferMemcpyKind_t kind, wginferStream_t stream) {
    cudaStream_t s = stream ? (cudaStream_t)stream : (cudaStream_t)0;
    checkCopyStatus(cudaMemcpyAsync(dst, src, size, toCudaMemcpyKind(kind), s));
}

wginferEvent_t createEvent() {
    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    return reinterpret_cast<wginferEvent_t>(event);
}

void recordEvent(wginferEvent_t event, wginferStream_t stream) {
    const auto native_event = reinterpret_cast<cudaEvent_t>(event);
    const auto native_stream = reinterpret_cast<cudaStream_t>(stream);
    CUDA_CHECK(cudaEventRecord(native_event, native_stream));
}

bool queryEvent(wginferEvent_t event) {
    const auto status = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (status == cudaErrorNotReady) {
        // Keep a normal pending query out of subsequent kernel launch checks.
        if (cudaPeekAtLastError() == cudaErrorNotReady) {
            (void)cudaGetLastError();
        }
        return false;
    }
    CUDA_CHECK(status);
    return true;
}

void streamWaitEvent(wginferStream_t stream, wginferEvent_t event) {
    const auto native_stream = reinterpret_cast<cudaStream_t>(stream);
    const auto native_event = reinterpret_cast<cudaEvent_t>(event);
    CUDA_CHECK(cudaStreamWaitEvent(native_stream, native_event, 0));
}

void destroyEvent(wginferEvent_t event) {
    cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event));
}

void synchronizeEvent(wginferEvent_t event) {
    CUDA_CHECK(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

static const WginferRuntimeAPI RUNTIME_API = {
    &getDeviceCount,
    &setDevice,
    &deviceSynchronize,
    &createStream,
    &destroyStream,
    &streamSynchronize,
    &mallocDevice,
    &freeDevice,
    &mallocHost,
    &freeHost,
    &memcpySync,
    &memcpyAsync,
    &getDevice,
    &createEvent,
    &recordEvent,
    &queryEvent,
    &streamWaitEvent,
    &destroyEvent,
    &synchronizeEvent,
};

} // namespace runtime_api

const WginferRuntimeAPI *getRuntimeAPI() {
    return &runtime_api::RUNTIME_API;
}

} // namespace wginfer::device::nvidia
