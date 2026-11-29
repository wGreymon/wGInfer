#include "page_pool.hpp"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace wginfer {

KVPagePool::KVPagePool(KVCacheSpec spec, size_t page_size, size_t num_pages)
    : _spec(spec), _page_size(page_size), _num_pages(num_pages) {
    if (spec.device != WGINFER_DEVICE_CPU && spec.device != WGINFER_DEVICE_NVIDIA) {
        throw std::invalid_argument("paged KV requires the CPU or NVIDIA backend");
    }
    if (!page_size || !num_pages || num_pages > static_cast<size_t>(std::numeric_limits<int32_t>::max()) ||
        num_pages > std::numeric_limits<size_t>::max() / page_size) {
        throw std::invalid_argument("invalid KV page pool capacity");
    }
    const size_t slots = num_pages * page_size;
    for (size_t i = 0; i < spec.layers; ++i) {
        _keys.push_back(Tensor::create({slots, spec.kv_heads, spec.key_dim}, spec.dtype, spec.device, spec.device_id));
        _values.push_back(Tensor::create({slots, spec.kv_heads, spec.value_dim}, spec.dtype, spec.device, spec.device_id));
    }
    _free.resize(num_pages);
    std::iota(_free.rbegin(), _free.rend(), 0);
}

size_t KVPagePool::freePages() const {
    std::lock_guard<std::mutex> lock(_mutex);
    return _free.size();
}

size_t KVPagePool::reservedBytes() const {
    if (_keys.empty()) return 0;
    return _keys.size() * (_keys[0]->numel() + _values[0]->numel()) * _keys[0]->elementSize();
}

void KVPagePool::acquire(std::vector<int32_t> &ids, size_t needed) {
    std::lock_guard<std::mutex> lock(_mutex);
    if (needed - ids.size() > _free.size()) throw std::runtime_error("KV page pool exhausted");
    if (needed > ids.capacity()) {
        ids.reserve(std::max(needed, std::min(_num_pages, 2 * ids.capacity())));
    }
    while (ids.size() < needed) {
        ids.push_back(_free.back());
        _free.pop_back();
    }
}

void KVPagePool::release(std::vector<int32_t> &ids, size_t keep) {
    std::lock_guard<std::mutex> lock(_mutex);
    while (ids.size() > keep) {
        _free.push_back(ids.back());
        ids.pop_back();
    }
}

void KVPageTable::trim(size_t keep) {
    if (keep < _ids.size()) {
        _pool->release(_ids, keep);
        _contiguous_pages = std::min(_contiguous_pages, keep);
        _uploaded = std::min(_uploaded, keep);
    }
}

void KVPageTable::extend(size_t tokens) {
    const size_t page_size = _pool->pageSize();
    const size_t needed = tokens / page_size + (tokens % page_size != 0);
    const size_t previous = _ids.size();
    if (needed <= previous) return;
    _pool->acquire(_ids, needed);
    try {
        while (_contiguous_pages < needed &&
               static_cast<size_t>(_ids[_contiguous_pages]) == static_cast<size_t>(_ids[0]) + _contiguous_pages) {
            ++_contiguous_pages;
        }
        const auto &spec = _pool->_spec;
        if (contiguous() || spec.device == WGINFER_DEVICE_CPU) return;
        if (!_device_ids || _device_ids->numel() < needed) {
            const size_t capacity = _device_ids ? std::min(_pool->numPages(), 2 * _device_ids->numel()) : needed;
            auto replacement = Tensor::create({std::max(needed, capacity)}, WGINFER_DTYPE_I32, spec.device, spec.device_id);
            replacement->slice(0, 0, needed)->load(_ids.data());
            _device_ids = std::move(replacement);
        } else {
            _device_ids->slice(0, _uploaded, needed)->load(_ids.data() + _uploaded);
        }
        _uploaded = needed;
    } catch (...) {
        trim(previous);
        throw;
    }
}

const int32_t *KVPageTable::backendIds() const {
    if (_pool->_spec.device == WGINFER_DEVICE_CPU) return _ids.data();
    return _device_ids ? reinterpret_cast<const int32_t *>(_device_ids->data()) : nullptr;
}

std::vector<KVWriteRun> KVPageTable::writeRuns(size_t first, size_t count) const {
    const size_t page_size = _pool->pageSize();
    const size_t capacity = _ids.size() * page_size;
    if (first > capacity || count > capacity - first) throw std::out_of_range("KV write exceeds reserved pages");
    if (contiguous() && count) return {{0, static_cast<size_t>(_ids.front()) * page_size + first, count}};
    std::vector<KVWriteRun> runs;
    for (size_t i = 0; i < count;) {
        const size_t logical = first + i, offset = logical % page_size;
        const size_t row = static_cast<size_t>(_ids[logical / page_size]) * page_size + offset;
        const size_t length = std::min(count - i, page_size - offset);
        if (!runs.empty() && runs.back().physical_row + runs.back().count == row) {
            runs.back().count += length;
        } else {
            runs.push_back({i, row, length});
        }
        i += length;
    }
    return runs;
}

KVPageTable::Reservation::Reservation(KVPageTable *table, size_t tokens)
    : _table(table), _previous(table ? table->_ids.size() : 0) {
    if (table) table->extend(tokens);
}

KVPageTable::Reservation::~Reservation() {
    if (_table) _table->trim(_previous);
}

} // namespace wginfer
