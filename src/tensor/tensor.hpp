#pragma once
#include "../core/wginfer_core.hpp"

#include <initializer_list>
#include <vector>

namespace wginfer {

class Tensor;
using tensor_t = std::shared_ptr<Tensor>;

struct TensorMeta {
    wginferDataType_t dtype;
    std::vector<size_t> shape;
    std::vector<ptrdiff_t> strides; // 以元素为单位，计算每个维度上元素的偏移量
    size_t numel;
};

// 逻辑上组织张量：shape、strides、offset
// 物理上组织张量：storage
class Tensor {
private:
    friend class TensorBuffer;
    TensorMeta _meta;
    core::storage_t _storage;
    size_t _offset; // 以字节为单位，记录该张量在storage中的起始位置(一个storage存储不同的张量)
    Tensor(TensorMeta meta, core::storage_t storage, size_t offset = 0);

public:
    static tensor_t create(
        const std::vector<size_t> &shape,
        wginferDataType_t dtype,
        wginferDeviceType_t device_type = WGINFER_DEVICE_CPU,
        int device = 0);

    // Contiguous prefix of an existing allocation, retaining its ownership.
    static tensor_t fromStorage(core::storage_t storage, size_t numel, wginferDataType_t dtype);
    static tensor_t fromExternal(
        core::storage_t storage,
        const std::vector<size_t> &shape,
        const std::vector<ptrdiff_t> &strides,
        wginferDataType_t dtype,
        size_t byte_offset = 0);
    static tensor_t fromWorkspace(core::StorageWorkspace &workspace, const std::vector<size_t> &shape,
                                  wginferDataType_t dtype, wginferStream_t stream = nullptr);

    ~Tensor() = default;
    
    // Info
    std::byte *data();
    const std::byte *data() const;
    size_t ndim() const;
    const std::vector<size_t> &shape() const;
    const std::vector<ptrdiff_t> &strides() const;
    wginferDataType_t dtype() const;
    wginferDeviceType_t deviceType() const;
    int deviceId() const;
    size_t numel() const;
    size_t elementSize() const;

    std::string info() const;
    void debug() const;

    bool isContiguous() const;

    // Return a zero-copy leading-axis concatenation when the slices share adjacent storage.
    static tensor_t joinRows(std::initializer_list<tensor_t> parts);

    // Meta Transform
    tensor_t permute(const std::vector<size_t> &order) const;
    tensor_t slice(size_t dim, size_t start, size_t end) const;
    // Share storage and offset for a contiguous source. Other layouts return nullptr.
    tensor_t view(const std::vector<size_t> &shape) const;

    // Load data from host memory
    void load(const void *src);

    // A contiguous view shares storage and offset. Otherwise copy on stream.
    tensor_t contiguous() const;
    tensor_t contiguous(wginferStream_t stream) const;

    // Challenging features
    tensor_t reshape(const std::vector<size_t> &shape) const;
    tensor_t to(wginferDeviceType_t device_type, int device = -1) const;
};

// Scratch storage for one ordered execution stream. Each shape gets a contiguous
// view. Earlier views retain their shape and can share bytes with later outputs.
class TensorBuffer {
public:
    tensor_t get(const std::vector<size_t> &shape, wginferDataType_t dtype,
                 wginferDeviceType_t device_type = WGINFER_DEVICE_CPU, int device = 0);

private:
    tensor_t _tensor;
};

} // namespace wginfer
