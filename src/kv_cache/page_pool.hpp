#pragma once

#include "../tensor/tensor.hpp"

#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace wginfer {

struct KVCacheSpec {
    size_t layers, kv_heads, key_dim, value_dim;
    wginferDataType_t dtype;
    wginferDeviceType_t device;
    int device_id;
};

struct KVWriteRun {
    size_t input_row;
    size_t physical_row;
    size_t count;
};

class KVPagePool {
    friend class KVPageTable;
    KVCacheSpec _spec;
    size_t _page_size, _num_pages;
    std::vector<tensor_t> _keys, _values;
    mutable std::mutex _mutex;
    std::vector<int32_t> _free;

    void acquire(std::vector<int32_t> &ids, size_t needed);
    void release(std::vector<int32_t> &ids, size_t keep);

public:
    KVPagePool(KVCacheSpec spec, size_t page_size, size_t num_pages);
    const tensor_t &keys(size_t layer) const { return _keys.at(layer); }
    const tensor_t &values(size_t layer) const { return _values.at(layer); }
    size_t pageSize() const { return _page_size; }
    size_t numPages() const { return _num_pages; }
    size_t freePages() const;
    size_t reservedBytes() const;
};

// A sequence owns its physical pages in logical order. All layers use this mapping.
class KVPageTable {
    std::shared_ptr<KVPagePool> _pool;
    std::vector<int32_t> _ids;
    tensor_t _device_ids;
    size_t _contiguous_pages = 0;
    size_t _uploaded = 0;

    void extend(size_t tokens);
    void trim(size_t keep);

public:
    explicit KVPageTable(std::shared_ptr<KVPagePool> pool) : _pool(std::move(pool)) {}
    ~KVPageTable() { reset(); }
    KVPageTable(const KVPageTable &) = delete;
    KVPageTable &operator=(const KVPageTable &) = delete;
    void reset() { trim(0); }
    const KVPagePool &pool() const { return *_pool; }
    const std::vector<int32_t> &ids() const { return _ids; }
    bool contiguous() const { return _contiguous_pages == _ids.size(); }
    const int32_t *backendIds() const;
    std::vector<KVWriteRun> writeRuns(size_t first, size_t count) const;

    // Reclaim an uncommitted tail on failure or after a non-advancing full-logits forward.
    class Reservation {
        KVPageTable *_table;
        size_t _previous;

    public:
        Reservation(KVPageTable *table, size_t tokens);
        ~Reservation();
        Reservation(const Reservation &) = delete;
        Reservation &operator=(const Reservation &) = delete;
        void commit() { _table = nullptr; }
    };
};

} // namespace wginfer
