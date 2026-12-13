#include "core.hpp"
#include "dlpack.hpp"
#include "core/context/context.hpp"
#include "core/storage/storage.hpp"
#include "utils.hpp"

#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace wginfer::pybind {

namespace {

dlpack::DLDevice to_dlpack_device(const Tensor &tensor) {
    switch (tensor.deviceType()) {
    case WGINFER_DEVICE_CPU:
        return {dlpack::kDLCPU, 0};
    case WGINFER_DEVICE_NVIDIA:
        return {dlpack::kDLCUDA, static_cast<int32_t>(tensor.deviceId())};
    default:
        throw std::runtime_error("Unsupported device type for DLPack");
    }
}

dlpack::DLDataType to_dlpack_dtype(wginferDataType_t dtype) {
    switch (dtype) {
    case WGINFER_DTYPE_BOOL:
        return {dlpack::kDLBool, 8, 1};
    case WGINFER_DTYPE_BYTE:
    case WGINFER_DTYPE_U8:
        return {dlpack::kDLUInt, 8, 1};
    case WGINFER_DTYPE_U16:
        return {dlpack::kDLUInt, 16, 1};
    case WGINFER_DTYPE_U32:
        return {dlpack::kDLUInt, 32, 1};
    case WGINFER_DTYPE_U64:
        return {dlpack::kDLUInt, 64, 1};
    case WGINFER_DTYPE_I8:
        return {dlpack::kDLInt, 8, 1};
    case WGINFER_DTYPE_I16:
        return {dlpack::kDLInt, 16, 1};
    case WGINFER_DTYPE_I32:
        return {dlpack::kDLInt, 32, 1};
    case WGINFER_DTYPE_I64:
        return {dlpack::kDLInt, 64, 1};
    case WGINFER_DTYPE_F16:
        return {dlpack::kDLFloat, 16, 1};
    case WGINFER_DTYPE_F32:
        return {dlpack::kDLFloat, 32, 1};
    case WGINFER_DTYPE_F64:
        return {dlpack::kDLFloat, 64, 1};
    case WGINFER_DTYPE_BF16:
        return {dlpack::kDLBfloat, 16, 1};
    default:
        throw std::invalid_argument("Unsupported dtype for DLPack export");
    }
}

wginferDataType_t from_dlpack_dtype(dlpack::DLDataType dtype) {
    if (dtype.lanes != 1) {
        throw std::invalid_argument("DLPack vectorized lanes != 1 are not supported");
    }
    switch (dtype.code) {
    case dlpack::kDLBool:
        if (dtype.bits == 8) return WGINFER_DTYPE_BOOL;
        break;
    case dlpack::kDLUInt:
        switch (dtype.bits) {
        case 8: return WGINFER_DTYPE_U8;
        case 16: return WGINFER_DTYPE_U16;
        case 32: return WGINFER_DTYPE_U32;
        case 64: return WGINFER_DTYPE_U64;
        default: break;
        }
        break;
    case dlpack::kDLInt:
        switch (dtype.bits) {
        case 8: return WGINFER_DTYPE_I8;
        case 16: return WGINFER_DTYPE_I16;
        case 32: return WGINFER_DTYPE_I32;
        case 64: return WGINFER_DTYPE_I64;
        default: break;
        }
        break;
    case dlpack::kDLFloat:
        switch (dtype.bits) {
        case 16: return WGINFER_DTYPE_F16;
        case 32: return WGINFER_DTYPE_F32;
        case 64: return WGINFER_DTYPE_F64;
        default: break;
        }
        break;
    case dlpack::kDLBfloat:
        if (dtype.bits == 16) return WGINFER_DTYPE_BF16;
        break;
    default:
        break;
    }
    throw std::invalid_argument("Unsupported DLPack dtype");
}

struct DLPackExportCtx {
    wginfer::tensor_t tensor;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    dlpack::DLManagedTensor managed{};
};

void dlpack_managed_deleter(dlpack::DLManagedTensor *self) {
    delete static_cast<DLPackExportCtx *>(self->manager_ctx);
}

void dlpack_capsule_destructor(PyObject *capsule) {
    if (!capsule) {
        return;
    }
    const char *name = PyCapsule_GetName(capsule);
    if (name != nullptr && std::strcmp(name, "dltensor") == 0) {
        auto *managed = static_cast<dlpack::DLManagedTensor *>(PyCapsule_GetPointer(capsule, "dltensor"));
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    }
}

struct DLManagedOwner {
    dlpack::DLManagedTensor *ptr = nullptr;
    ~DLManagedOwner() {
        if (ptr && ptr->deleter) {
            ptr->deleter(ptr);
        }
    }
};

} // namespace

std::vector<size_t> parse_sizes(py::handle obj) {
    std::vector<size_t> out;
    if (obj.is_none()) {
        return out;
    }
    for (const auto &item : py::reinterpret_borrow<py::iterable>(obj)) {
        out.push_back(py::cast<size_t>(item));
    }
    return out;
}

py::tuple to_tuple(const std::vector<size_t> &vals) {
    py::tuple out(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = py::int_(vals[i]);
    }
    return out;
}

py::tuple to_tuple(const std::vector<ptrdiff_t> &vals) {
    py::tuple out(vals.size());
    for (size_t i = 0; i < vals.size(); ++i) {
        out[i] = py::int_(vals[i]);
    }
    return out;
}

PyTensor::PyTensor(wginfer::tensor_t tensor) : tensor_(std::move(tensor)) {
    if (!tensor_) {
        throw std::runtime_error("Failed to create tensor");
    }
}

std::shared_ptr<PyTensor> PyTensor::create(
    py::object shape,
    wginferDataType_t dtype,
    wginferDeviceType_t device,
    int device_id) {
    return std::make_shared<PyTensor>(
        wginfer::Tensor::create(parse_sizes(shape), dtype, device, device_id));
}

const wginfer::tensor_t &PyTensor::tensor() const {
    return tensor_;
}

py::tuple PyTensor::shape() const {
    return to_tuple(tensor_->shape());
}

py::tuple PyTensor::strides() const {
    return to_tuple(tensor_->strides());
}

size_t PyTensor::ndim() const {
    return tensor_->ndim();
}

wginferDataType_t PyTensor::dtype() const {
    return tensor_->dtype();
}

wginferDeviceType_t PyTensor::device_type() const {
    return tensor_->deviceType();
}

int PyTensor::device_id() const {
    return tensor_->deviceId();
}

std::uintptr_t PyTensor::data_ptr() const {
    return reinterpret_cast<std::uintptr_t>(tensor_->data());
}

void PyTensor::debug() const {
    tensor_->debug();
}

void PyTensor::load(std::uintptr_t src_addr) const {
    tensor_->load(reinterpret_cast<const void *>(src_addr));
}

bool PyTensor::is_contiguous() const {
    return tensor_->isContiguous();
}

std::shared_ptr<PyTensor> PyTensor::contiguous(std::uintptr_t stream) const {
    return std::make_shared<PyTensor>(tensor_->contiguous(reinterpret_cast<wginferStream_t>(stream)));
}

size_t PyTensor::numel() const {
    return tensor_->numel();
}

std::shared_ptr<PyTensor> PyTensor::view(py::args args) const {
    auto result = tensor_->view(parse_sizes(args));
    if (!result) {
        throw std::runtime_error("view requires a contiguous source tensor");
    }
    return std::make_shared<PyTensor>(std::move(result));
}

std::shared_ptr<PyTensor> PyTensor::permute(py::args args) const {
    std::vector<size_t> order;
    order.reserve(args.size());
    for (const auto &item : args) {
        order.push_back(py::cast<size_t>(item));
    }
    return std::make_shared<PyTensor>(tensor_->permute(order));
}

std::shared_ptr<PyTensor> PyTensor::slice(size_t dim, size_t start, size_t end) const {
    return std::make_shared<PyTensor>(tensor_->slice(dim, start, end));
}

py::tuple PyTensor::dlpack_device() const {
    const dlpack::DLDevice dev = to_dlpack_device(*tensor_);
    return py::make_tuple(static_cast<int32_t>(dev.device_type), dev.device_id);
}

py::object PyTensor::dlpack(
    py::object stream,
    py::object max_version,
    py::object dl_device,
    py::object copy) const {
    (void)max_version;

    if (!copy.is_none() && py::cast<bool>(copy)) {
        PyErr_SetString(PyExc_BufferError, "copy=True is not supported by wginfer DLPack");
        throw py::error_already_set();
    }

    const dlpack::DLDevice dev = to_dlpack_device(*tensor_);
    if (!dl_device.is_none()) {
        py::tuple req = dl_device.cast<py::tuple>();
        if (req.size() != 2 ||
            req[0].cast<int32_t>() != static_cast<int32_t>(dev.device_type) ||
            req[1].cast<int32_t>() != dev.device_id) {
            PyErr_SetString(PyExc_BufferError, "Requested dl_device does not match tensor device");
            throw py::error_already_set();
        }
    }

    if (tensor_->deviceType() == WGINFER_DEVICE_NVIDIA && !stream.is_none()) {
        const int64_t stream_val = stream.cast<int64_t>();
        if (stream_val == 0) {
            PyErr_SetString(PyExc_BufferError, "stream=0 is invalid for CUDA DLPack export");
            throw py::error_already_set();
        }
        core::context().setDevice(WGINFER_DEVICE_NVIDIA, tensor_->deviceId());
        const WginferRuntimeAPI *api = core::context().runtime().api();
        if (stream_val == 2) {
            api->device_synchronize();
        } else if (stream_val != 1 && stream_val != -1) {
            device::CompletionEvent ev(api, nullptr);
            ev.wait(reinterpret_cast<wginferStream_t>(static_cast<std::uintptr_t>(stream_val)));
        }
    }

    const dlpack::DLDataType dl_dtype = to_dlpack_dtype(tensor_->dtype());
    auto ctx = std::make_unique<DLPackExportCtx>();
    ctx->tensor = tensor_;

    const auto &t_shape = tensor_->shape();
    const auto &t_strides = tensor_->strides();
    ctx->shape.reserve(t_shape.size());
    ctx->strides.reserve(t_strides.size());
    for (size_t s : t_shape) {
        ctx->shape.push_back(static_cast<int64_t>(s));
    }
    for (ptrdiff_t st : t_strides) {
        ctx->strides.push_back(static_cast<int64_t>(st));
    }

    ctx->managed.dl_tensor.data = tensor_->data();
    ctx->managed.dl_tensor.device = dev;
    ctx->managed.dl_tensor.ndim = static_cast<int32_t>(t_shape.size());
    ctx->managed.dl_tensor.dtype = dl_dtype;
    ctx->managed.dl_tensor.shape = ctx->shape.empty() ? nullptr : ctx->shape.data();
    ctx->managed.dl_tensor.strides = ctx->strides.empty() ? nullptr : ctx->strides.data();
    ctx->managed.dl_tensor.byte_offset = 0;
    ctx->managed.manager_ctx = ctx.get();
    ctx->managed.deleter = &dlpack_managed_deleter;

    PyObject *cap = PyCapsule_New(&ctx->managed, "dltensor", &dlpack_capsule_destructor);
    if (!cap) {
        throw py::error_already_set();
    }
    ctx.release();
    return py::reinterpret_steal<py::object>(cap);
}

std::shared_ptr<PyTensor> PyTensor::from_dlpack(py::object obj) {
    py::object cap;
    if (PyCapsule_CheckExact(obj.ptr())) {
        cap = obj;
    } else if (py::hasattr(obj, "__dlpack__")) {
        py::object dlpack_fn = obj.attr("__dlpack__");
        bool is_cuda = false;
        if (py::hasattr(obj, "__dlpack_device__")) {
            py::tuple dev = obj.attr("__dlpack_device__")().cast<py::tuple>();
            if (dev.size() == 2 && dev[0].cast<int32_t>() == static_cast<int32_t>(dlpack::kDLCUDA)) {
                is_cuda = true;
            }
        }
        cap = is_cuda ? dlpack_fn(py::arg("stream") = 1) : dlpack_fn();
    } else {
        throw std::invalid_argument("Object does not implement __dlpack__ and is not a DLPack capsule");
    }

    if (!PyCapsule_IsValid(cap.ptr(), "dltensor")) {
        throw std::invalid_argument("Expected an unconsumed DLPack 'dltensor' capsule");
    }
    auto *managed = static_cast<dlpack::DLManagedTensor *>(PyCapsule_GetPointer(cap.ptr(), "dltensor"));
    if (!managed) {
        throw std::invalid_argument("DLPack capsule has null DLManagedTensor");
    }

    const dlpack::DLTensor &dl = managed->dl_tensor;
    wginferDeviceType_t device_type = WGINFER_DEVICE_CPU;
    int device_id = 0;
    if (dl.device.device_type == dlpack::kDLCPU) {
        device_type = WGINFER_DEVICE_CPU;
        device_id = 0;
    } else if (dl.device.device_type == dlpack::kDLCUDA) {
        device_type = WGINFER_DEVICE_NVIDIA;
        device_id = dl.device.device_id;
    } else {
        throw std::invalid_argument("Unsupported DLPack device type");
    }

    const wginferDataType_t dtype = from_dlpack_dtype(dl.dtype);
    if (dl.ndim < 0) {
        throw std::invalid_argument("DLPack ndim must be non-negative");
    }
    const size_t ndim = static_cast<size_t>(dl.ndim);
    if (ndim > 0 && dl.shape == nullptr) {
        throw std::invalid_argument("DLPack tensor has non-zero rank but null shape");
    }

    std::vector<size_t> shape(ndim);
    for (size_t i = 0; i < ndim; ++i) {
        if (dl.shape[i] < 0) {
            throw std::invalid_argument("DLPack shape dimensions must be non-negative");
        }
        shape[i] = static_cast<size_t>(dl.shape[i]);
    }

    std::vector<ptrdiff_t> strides(ndim);
    if (dl.strides != nullptr) {
        for (size_t i = 0; i < ndim; ++i) {
            if (dl.strides[i] < 0) {
                throw std::invalid_argument("DLPack negative strides are not supported");
            }
            strides[i] = static_cast<ptrdiff_t>(dl.strides[i]);
        }
    } else {
        size_t expected = 1;
        for (size_t i = ndim; i > 0; --i) {
            if (expected > static_cast<size_t>(std::numeric_limits<ptrdiff_t>::max())) {
                throw std::overflow_error("DLPack stride exceeds ptrdiff_t");
            }
            strides[i - 1] = static_cast<ptrdiff_t>(expected);
            if (shape[i - 1] != 0 && expected > std::numeric_limits<size_t>::max() / shape[i - 1]) {
                throw std::overflow_error("DLPack element count exceeds size_t");
            }
            expected *= shape[i - 1];
        }
    }

    size_t numel = 1;
    size_t max_elem_offset = 0;
    for (size_t i = 0; i < ndim; ++i) {
        if (shape[i] != 0 && numel > std::numeric_limits<size_t>::max() / shape[i]) {
            throw std::overflow_error("DLPack element count exceeds size_t");
        }
        numel *= shape[i];
        if (shape[i] > 1) {
            const size_t step = static_cast<size_t>(strides[i]);
            const size_t count_m1 = shape[i] - 1;
            if (step != 0 && count_m1 > std::numeric_limits<size_t>::max() / step) {
                throw std::overflow_error("DLPack stride span exceeds size_t");
            }
            const size_t axis_span = count_m1 * step;
            if (max_elem_offset > std::numeric_limits<size_t>::max() - axis_span) {
                throw std::overflow_error("DLPack stride span exceeds size_t");
            }
            max_elem_offset += axis_span;
        }
    }

    const size_t elem_size = utils::dsize(dtype);
    const size_t required_elems = (numel == 0) ? 0 : (max_elem_offset + 1);
    if (elem_size != 0 && required_elems > std::numeric_limits<size_t>::max() / elem_size) {
        throw std::overflow_error("DLPack byte size exceeds size_t");
    }
    const size_t extent_bytes = required_elems * elem_size;
    if (dl.byte_offset > std::numeric_limits<size_t>::max() - extent_bytes) {
        throw std::overflow_error("DLPack byte offset + extent exceeds size_t");
    }
    const size_t required_bytes = static_cast<size_t>(dl.byte_offset) + extent_bytes;
    if (dl.data == nullptr && required_bytes > 0) {
        throw std::invalid_argument("DLPack tensor has null data with non-zero required bytes");
    }

    if (PyCapsule_SetName(cap.ptr(), "used_dltensor") != 0) {
        throw py::error_already_set();
    }

    DLManagedOwner owner{managed};
    auto deleter_fn = [managed]() {
        if (managed && managed->deleter) {
            managed->deleter(managed);
        }
    };
    auto storage = core::Storage::fromExternal(
        static_cast<std::byte *>(dl.data),
        required_bytes,
        device_type,
        device_id,
        std::move(deleter_fn));
    owner.ptr = nullptr;

    auto tensor = Tensor::fromExternal(
        std::move(storage),
        std::move(shape),
        std::move(strides),
        dtype,
        static_cast<size_t>(dl.byte_offset));
    return std::make_shared<PyTensor>(std::move(tensor));
}

} // namespace wginfer::pybind
