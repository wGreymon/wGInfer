#include "tensor.hpp"
#include "../ops/rearrange/op.hpp"

#include "../utils.hpp"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>

#include <iostream>

namespace wginfer {

namespace {
size_t checkedProduct(size_t lhs, size_t rhs, const char *error) {
    if (rhs != 0 && lhs > std::numeric_limits<size_t>::max() / rhs) {
        throw std::overflow_error(error);
    }
    return lhs * rhs;
}

TensorMeta contiguousMeta(const std::vector<size_t> &shape, wginferDataType_t dtype) {
    TensorMeta meta{dtype, shape, std::vector<ptrdiff_t>(shape.size()), 1};
    for (size_t i = shape.size(); i > 0; --i) {
        if (meta.numel > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
            throw std::overflow_error("Tensor stride exceeds ptrdiff_t");
        }
        meta.strides[i - 1] = static_cast<ptrdiff_t>(meta.numel);
        meta.numel = checkedProduct(meta.numel, shape[i - 1], "Tensor element count exceeds size_t");
    }
    return meta;
}
} // namespace

Tensor::Tensor(TensorMeta meta, core::storage_t storage, size_t offset)
    : _meta(std::move(meta)), _storage(std::move(storage)), _offset(offset) {}

/*
Tensor::create(shape, dtype, device_type, device_id)
    |
    |-- 计算 strides / numel / TensorMeta
    |
    |-- Context
    |     |
    |     |-- setDevice(device_type, device_id)
    |     |-- runtime()
    |
    |-- Runtime
    |     |
    |     |-- allocateDeviceStorage(size)
    |     |      |
    |     |      |-- Allocator::allocate(size)
    |     |      |-- 包装成 Storage
    |     |
    |     |-- 或 allocateHostStorage(size)
    |
    |-- new Tensor(meta, storage, offset=0)
    |
    ---> shared_ptr<Tensor>
*/
tensor_t Tensor::create(const std::vector<size_t> &shape,
                        wginferDataType_t dtype,
                        wginferDeviceType_t device_type,
                        int device) {
    auto meta = contiguousMeta(shape, dtype);
    const size_t bytes = checkedProduct(meta.numel, utils::dsize(dtype), "Tensor byte size exceeds size_t");
    core::storage_t storage;

    // 针对cpu的性能优化：
    // 如果需要创建CPU上的tensor，但是当前的runtime是GPU，不需要切换到CPU_runtime，
    // 因为GPU_API也提供hostMalloc
    if (device_type == WGINFER_DEVICE_CPU && core::context().runtime().deviceType() != WGINFER_DEVICE_CPU) {
        storage = core::context().runtime().allocateHostStorage(bytes);
    } else {
        core::context().setDevice(device_type, device);
        storage = core::context().runtime().allocateDeviceStorage(bytes);
    }
    return tensor_t(new Tensor(std::move(meta), std::move(storage)));
}

tensor_t Tensor::fromStorage(core::storage_t storage, size_t numel, wginferDataType_t dtype) {
    if (!storage || numel > storage->size() / utils::dsize(dtype)) {
        throw std::invalid_argument("Tensor exceeds storage capacity");
    }
    return tensor_t(new Tensor({dtype, {numel}, {1}, numel}, std::move(storage)));
}

tensor_t Tensor::fromExternal(
    core::storage_t storage,
    const std::vector<size_t> &shape,
    const std::vector<ptrdiff_t> &strides,
    wginferDataType_t dtype,
    size_t byte_offset) {
    if (!storage) {
        throw std::invalid_argument("Tensor::fromExternal: storage must not be null");
    }
    if (shape.size() != strides.size()) {
        throw std::invalid_argument("Tensor::fromExternal: shape and strides rank mismatch");
    }
    const size_t elem_size = utils::dsize(dtype);
    if (elem_size == 0) {
        throw std::invalid_argument("Tensor::fromExternal: invalid dtype");
    }

    size_t numel = 1;
    size_t max_elem_offset = 0;
    for (size_t i = 0; i < shape.size(); ++i) {
        if (strides[i] < 0) {
            throw std::invalid_argument("Tensor::fromExternal: negative strides are not supported");
        }
        numel = checkedProduct(numel, shape[i], "Tensor element count exceeds size_t");
        if (shape[i] > 1) {
            const size_t axis_span = checkedProduct(
                shape[i] - 1, static_cast<size_t>(strides[i]), "Tensor stride span exceeds size_t");
            if (max_elem_offset > std::numeric_limits<size_t>::max() - axis_span) {
                throw std::overflow_error("Tensor stride span exceeds size_t");
            }
            max_elem_offset += axis_span;
        }
    }

    const size_t required_elems = (numel == 0) ? 0 : (max_elem_offset + 1);
    const size_t required_bytes = checkedProduct(required_elems, elem_size, "Tensor byte size exceeds size_t");
    if (byte_offset > storage->size() || required_bytes > storage->size() - byte_offset) {
        throw std::invalid_argument("Tensor::fromExternal: storage is smaller than tensor extent");
    }

    TensorMeta meta{dtype, shape, strides, numel};
    return tensor_t(new Tensor(std::move(meta), std::move(storage), byte_offset));
}

tensor_t Tensor::fromWorkspace(core::StorageWorkspace &workspace, const std::vector<size_t> &shape,
                               wginferDataType_t dtype, wginferStream_t stream) {
    auto meta = contiguousMeta(shape, dtype);
    const size_t bytes = checkedProduct(meta.numel, utils::dsize(dtype), "Tensor byte size exceeds size_t");
    auto storage = workspace.acquireAtLeast(bytes, stream);
    return tensor_t(new Tensor(std::move(meta), std::move(storage)));
}

tensor_t TensorBuffer::get(const std::vector<size_t> &shape, wginferDataType_t dtype,
                           wginferDeviceType_t device_type, int device) {
    if (!_tensor || _tensor->deviceType() != device_type || _tensor->deviceId() != device) {
        _tensor = Tensor::create(shape, dtype, device_type, device);
    } else if (_tensor->shape() != shape || _tensor->dtype() != dtype) {
        auto meta = contiguousMeta(shape, dtype);
        const size_t bytes = checkedProduct(meta.numel, utils::dsize(dtype), "Tensor byte size exceeds size_t");
        auto storage = _tensor->_storage;
        if (bytes > storage->size()) {
            storage = storage->allocateLike(bytes);
        }
        _tensor = tensor_t(new Tensor(std::move(meta), std::move(storage)));
    }
    return _tensor;
}

std::byte *Tensor::data() {
    return _storage->memory() + _offset;
}

const std::byte *Tensor::data() const {
    return _storage->memory() + _offset;
}

size_t Tensor::ndim() const {
    return _meta.shape.size();
}

const std::vector<size_t> &Tensor::shape() const {
    return _meta.shape;
}

const std::vector<ptrdiff_t> &Tensor::strides() const {
    return _meta.strides;
}

wginferDataType_t Tensor::dtype() const {
    return _meta.dtype;
}

wginferDeviceType_t Tensor::deviceType() const {
    return _storage->deviceType();
}

int Tensor::deviceId() const {
    return _storage->deviceId();
}

size_t Tensor::numel() const {
    return _meta.numel;
}

size_t Tensor::elementSize() const {
    return utils::dsize(_meta.dtype);
}

std::string Tensor::info() const {
    std::stringstream ss;

    ss << "Tensor: "
       << "shape[ ";
    for (auto s : this->shape()) {
        ss << s << " ";
    }
    ss << "] strides[ ";
    for (auto s : this->strides()) {
        ss << s << " ";
    }
    ss << "] dtype=" << this->dtype();

    return ss.str();
}

template <typename T>
void print_data(const T *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, size_t dim) {
    if (dim == shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            if constexpr (std::is_same_v<T, bf16_t> || std::is_same_v<T, fp16_t>) {
                std::cout << utils::cast<float>(data[i * strides[dim]]) << " ";
            } else {
                std::cout << data[i * strides[dim]] << " ";
            }
        }
        std::cout << std::endl;
    } else if (dim < shape.size() - 1) {
        for (size_t i = 0; i < shape[dim]; i++) {
            print_data(data + i * strides[dim], shape, strides, dim + 1);
        }
    }
}

void debug_print(const std::byte *data, const std::vector<size_t> &shape, const std::vector<ptrdiff_t> &strides, wginferDataType_t dtype) {
    switch (dtype) {
    case WGINFER_DTYPE_BYTE:
        return print_data(reinterpret_cast<const char *>(data), shape, strides, 0);
    case WGINFER_DTYPE_BOOL:
        return print_data(reinterpret_cast<const bool *>(data), shape, strides, 0);
    case WGINFER_DTYPE_I8:
        return print_data(reinterpret_cast<const int8_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_I16:
        return print_data(reinterpret_cast<const int16_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_I32:
        return print_data(reinterpret_cast<const int32_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_I64:
        return print_data(reinterpret_cast<const int64_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_U8:
        return print_data(reinterpret_cast<const uint8_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_U16:
        return print_data(reinterpret_cast<const uint16_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_U32:
        return print_data(reinterpret_cast<const uint32_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_U64:
        return print_data(reinterpret_cast<const uint64_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_F16:
        return print_data(reinterpret_cast<const fp16_t *>(data), shape, strides, 0);
    case WGINFER_DTYPE_F32:
        return print_data(reinterpret_cast<const float *>(data), shape, strides, 0);
    case WGINFER_DTYPE_F64:
        return print_data(reinterpret_cast<const double *>(data), shape, strides, 0);
    case WGINFER_DTYPE_BF16:
        return print_data(reinterpret_cast<const bf16_t *>(data), shape, strides, 0);
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

void Tensor::debug() const {
    core::context().setDevice(this->deviceType(), this->deviceId());
    core::context().runtime().api()->device_synchronize();
    std::cout << this->info() << std::endl;
    if (this->deviceType() == WGINFER_DEVICE_CPU) {
        debug_print(this->data(), this->shape(), this->strides(), this->dtype());
    } else {
        tensor_t contig = this->isContiguous() ? nullptr : this->contiguous();
        const Tensor *src = contig ? contig.get() : this;
        auto tmp_tensor = create(src->shape(), src->dtype(), WGINFER_DEVICE_CPU, 0);
        if (src->numel() > 0) {
            core::context().runtime().api()->device_synchronize();
            core::context().runtime().api()->memcpy_sync(
                tmp_tensor->data(),
                src->data(),
                src->numel() * src->elementSize(),
                WGINFER_MEMCPY_D2H);
        }
        debug_print(tmp_tensor->data(), tmp_tensor->shape(), tmp_tensor->strides(), tmp_tensor->dtype());
    }
}

// 连续：指元素在内存中排布方式与tensor按行优先展开的顺序一致
// 判断公式：stride[i] = stride[i+1] * shape[i+1]
bool Tensor::isContiguous() const {
    if (numel() == 0) {
        return true;
    }

    size_t expected_stride = 1;
    for (size_t i = ndim(); i > 0; --i) {
        const size_t extent = shape()[i - 1];
        // Axes of length one never advance the data pointer.
        if (extent != 1 && static_cast<size_t>(strides()[i - 1]) != expected_stride) {
            return false;
        }
        expected_stride *= extent;
    }
    return true;
}

// 重排序列维度：不复制数据，需要调整shape和strides
// 即重排列shape，按照相同的顺序重排strides，storage和offset原样复用
tensor_t Tensor::permute(const std::vector<size_t> &order) const {
    CHECK_ARGUMENT(order.size() == ndim(), "order size != tensor ndim");

    // 检查每个维度是否只出现一次
    std::vector<bool> used(ndim(), false);
    for (auto index:order) {
        CHECK_ARGUMENT(index < ndim(), "order index out of dim range");
        CHECK_ARGUMENT(!used[index], "index repition");
        used[index] = true;
    }

    // 1. 创建新的meta
    wginfer::TensorMeta new_meta = _meta;
    for (size_t i = 0; i < order.size(); ++i) {
        new_meta.shape[i] = _meta.shape[order[i]];
        new_meta.strides[i] = _meta.strides[order[i]];
    }

    // 不需要复制为新的数据，所以storage不用改变
    return tensor_t(new Tensor(std::move(new_meta), _storage, _offset));
}

// view:改变张量的形状，不复制数据
// offset不变，根据新的shape计算新的strides
// 连续型数据张量：直接重塑meta即可
tensor_t Tensor::joinRows(std::initializer_list<tensor_t> parts) {
    if (parts.size() == 0 || !*parts.begin() || (*parts.begin())->ndim() == 0) {
        return nullptr;
    }
    const auto &first = *parts.begin();
    auto shape = first->shape();
    shape[0] = 0;
    size_t offset = first->_offset;
    for (const auto &part : parts) {
        if (!part || part->numel() == 0 || part->_storage != first->_storage || part->_offset != offset ||
            part->dtype() != first->dtype() || part->ndim() != shape.size() || !part->isContiguous() ||
            !std::equal(shape.begin() + 1, shape.end(), part->shape().begin() + 1)) {
            return nullptr;
        }
        offset += part->numel() * part->elementSize();
        shape[0] += part->shape()[0];
    }
    return tensor_t(new Tensor(contiguousMeta(shape, first->dtype()), first->_storage, first->_offset));
}

tensor_t Tensor::view(const std::vector<size_t> &shape) const {
    auto meta = contiguousMeta(shape, dtype());
    CHECK_ARGUMENT(meta.numel == numel(), "view must preserve the element count");
    if (!isContiguous()) {
        return nullptr;
    }
    return tensor_t(new Tensor(std::move(meta), _storage, _offset));
}

// 切片：返回原数组的某个部分
// 不复制数据只调整shape和offset，在底层和原本张量共享数据
// stride不变，因为底层内存的位置并没有改动
// 张量在内存中布局的关键：offset(起始位置)、shape(每个维度的范围)、strides(如何遍历：遍历到不同维度的步长)
// offset是字节单位，strides是元素单位(个数)
tensor_t Tensor::slice(size_t dim, size_t start, size_t end) const {
    // 1. 边界检查
    CHECK_ARGUMENT(dim < ndim(), "dim out of range");
    CHECK_ARGUMENT(start < end, "start must less than end");
    CHECK_ARGUMENT(end <= shape()[dim], "end out of range");

    // 2. 创建新的meta
    wginfer::TensorMeta new_meta = _meta;
    new_meta.shape[dim] = end - start;
    new_meta.numel = (numel() / shape()[dim]) * (end - start);

    // 3. 计算offset
    // strides以元素为单位，计算每个维度上元素的偏移量；offset以字节为单位，记录该张量在storage中的起始位置
    size_t new_offset = _offset;
    if (new_meta.numel != 0) {
        new_offset += start * strides()[dim] * elementSize();
    }

    return tensor_t(new Tensor(std::move(new_meta), _storage, new_offset));
}

void Tensor::load(const void *src) {
    if (numel() == 0) {
        return;
    }
    CHECK_ARGUMENT(src != nullptr, "src must not be null");
    CHECK_ARGUMENT(isContiguous(), "load only supports contiguous tensors");

    core::context().setDevice(this->deviceType(), this->deviceId());
    const WginferRuntimeAPI *api = core::context().runtime().api();

    size_t size_bytes = this->numel() * this->elementSize();
    wginferMemcpyKind_t kind =
        (this->deviceType() == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_H2D;

    api->memcpy_sync(this->data(), src, size_bytes, kind);
}


tensor_t Tensor::contiguous() const {
    return contiguous(nullptr);
}

tensor_t Tensor::contiguous(wginferStream_t stream) const {
    if (isContiguous()) {
        return tensor_t(new Tensor(_meta, _storage, _offset));
    }
    auto meta = contiguousMeta(shape(), dtype());
    auto storage = _storage->allocateLike(numel() * elementSize());
    auto out = tensor_t(new Tensor(std::move(meta), std::move(storage)));
    ops::rearrange(*out, *this, stream);
    return out;
}

tensor_t Tensor::reshape(const std::vector<size_t> &shape) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

tensor_t Tensor::to(wginferDeviceType_t device_type, int device) const {
    TO_BE_IMPLEMENTED();
    return std::shared_ptr<Tensor>(new Tensor(_meta, _storage));
}

} // namespace wginfer
