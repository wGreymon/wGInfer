#pragma once

#include "allocator.hpp"

namespace wginfer::core::allocators {

class NaiveAllocator : public MemoryAllocator {
public:
    NaiveAllocator(wginferDeviceType_t device_type, int device_id, AllocationKind kind)
        : MemoryAllocator(device_type, device_id, kind) {}
    ~NaiveAllocator() = default;
    std::byte *allocate(size_t size) override;
    void release(std::byte *memory) override;
};

// TODO：内存池、缓存分配器、size class复用，避免频繁的cudaMalloc/cudaFree

} // namespace wginfer::core::allocators
