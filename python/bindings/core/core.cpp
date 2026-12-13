#include "ops/rope/op.hpp"
#include "core.hpp"
#include "core/workspace/storage_workspace.hpp"

#include <pybind11/stl.h>

#include <string>

namespace py = pybind11;

namespace wginfer::pybind {

namespace {

void bind_enums(py::module_ &m) {
    py::enum_<wginferDeviceType_t>(m, "DeviceType")
        .value("CPU", WGINFER_DEVICE_CPU)
        .value("NVIDIA", WGINFER_DEVICE_NVIDIA)
        .value("METAX", WGINFER_DEVICE_METAX)
        .value("COUNT", WGINFER_DEVICE_TYPE_COUNT);

    py::enum_<wginferDataType_t>(m, "DataType")
        .value("INVALID", WGINFER_DTYPE_INVALID)
        .value("BYTE", WGINFER_DTYPE_BYTE)
        .value("BOOL", WGINFER_DTYPE_BOOL)
        .value("I8", WGINFER_DTYPE_I8)
        .value("I16", WGINFER_DTYPE_I16)
        .value("I32", WGINFER_DTYPE_I32)
        .value("I64", WGINFER_DTYPE_I64)
        .value("U8", WGINFER_DTYPE_U8)
        .value("U16", WGINFER_DTYPE_U16)
        .value("U32", WGINFER_DTYPE_U32)
        .value("U64", WGINFER_DTYPE_U64)
        .value("F8", WGINFER_DTYPE_F8)
        .value("F16", WGINFER_DTYPE_F16)
        .value("F32", WGINFER_DTYPE_F32)
        .value("F64", WGINFER_DTYPE_F64)
        .value("BF16", WGINFER_DTYPE_BF16);

    py::enum_<wginferMemcpyKind_t>(m, "MemcpyKind")
        .value("H2H", WGINFER_MEMCPY_H2H)
        .value("H2D", WGINFER_MEMCPY_H2D)
        .value("D2H", WGINFER_MEMCPY_D2H)
        .value("D2D", WGINFER_MEMCPY_D2D);
}

void bind_workspace(py::module_ &m) {
    py::class_<core::StorageWorkspace>(m, "StorageWorkspace")
        .def(py::init([](size_t capacity, wginferDeviceType_t device, int device_id) {
            auto &ctx = core::context();
            ctx.setDevice(device, device_id);
            return std::make_unique<core::StorageWorkspace>(ctx.runtime(), capacity);
        }), py::arg("capacity") = 0, py::arg("device") = WGINFER_DEVICE_CPU, py::arg("device_id") = 0,
            "Reserve an initial capacity in bytes for temporary tensors.")
        .def_property_readonly("capacity", &core::StorageWorkspace::capacity, "Currently reserved bytes.")
        .def("acquire_tensor", [](core::StorageWorkspace &workspace, const std::vector<size_t> &shape,
                                  wginferDataType_t dtype, std::uintptr_t stream) {
            return std::make_shared<PyTensor>(Tensor::fromWorkspace(
                workspace, shape, dtype, reinterpret_cast<wginferStream_t>(stream)));
        }, py::arg("shape"), py::arg("dtype") = WGINFER_DTYPE_BYTE, py::arg("stream") = 0,
            py::call_guard<py::gil_scoped_release>(),
            "Borrow a contiguous tensor, growing the buffer if needed. Growth discards prior contents. "
            "Use the tensor on the supplied stream and keep that stream alive through the last view. "
            "For a per-thread stream, release the last view on the submitting thread.")
        .def("acquire", [](core::StorageWorkspace &workspace, size_t numel, wginferDataType_t dtype,
                           std::uintptr_t stream) {
            return std::make_shared<PyTensor>(Tensor::fromStorage(
                workspace.acquire(reinterpret_cast<wginferStream_t>(stream)), numel, dtype));
        }, py::arg("numel"), py::arg("dtype") = WGINFER_DTYPE_BYTE, py::arg("stream") = 0,
            "Borrow a flat tensor. Submit all uses on this stream and keep the stream alive "
            "until the tensor and its last view are released. For a per-thread stream, "
            "release the last view on the submitting thread.");
}

void bind_runtime(py::module_ &m) {
    py::class_<device::CompletionEvent>(m, "CompletionEvent")
        .def("query", &device::CompletionEvent::query, "Check whether the recorded work has completed.")
        .def("synchronize", &device::CompletionEvent::synchronize, py::call_guard<py::gil_scoped_release>(),
             "Wait on the host for the recorded work to finish.")
        .def("wait", [](const device::CompletionEvent &event, std::uintptr_t stream) {
            event.wait(reinterpret_cast<wginferStream_t>(stream));
        }, py::arg("stream") = 0, "Enqueue a wait on a stream of the recording device.");

    py::class_<PyRuntimeAPI>(m, "RuntimeAPI")
        .def(py::init<wginferDeviceType_t>(), py::arg("device_type"))
        .def("get_device_count", &PyRuntimeAPI::get_device_count)
        .def("set_device", &PyRuntimeAPI::set_device, py::arg("device_id"))
        .def("device_synchronize", &PyRuntimeAPI::device_synchronize, py::call_guard<py::gil_scoped_release>())
        .def("create_stream", &PyRuntimeAPI::create_stream)
        .def("destroy_stream", &PyRuntimeAPI::destroy_stream, py::arg("stream"))
        .def("stream_synchronize", &PyRuntimeAPI::stream_synchronize, py::arg("stream"),
             py::call_guard<py::gil_scoped_release>())
        .def("record_event", &PyRuntimeAPI::record_event, py::arg("stream") = 0,
             "Record completion of prior work on the current device's stream.")
        .def("malloc_device", &PyRuntimeAPI::malloc_device, py::arg("size"))
        .def("free_device", &PyRuntimeAPI::free_device, py::arg("ptr"))
        .def("malloc_host", &PyRuntimeAPI::malloc_host, py::arg("size"))
        .def("free_host", &PyRuntimeAPI::free_host, py::arg("ptr"))
        .def(
            "memcpy_sync",
            &PyRuntimeAPI::memcpy_sync,
            py::arg("dst"),
            py::arg("src"),
            py::arg("size"),
            py::arg("kind"),
            py::call_guard<py::gil_scoped_release>())
        .def(
            "memcpy_async",
            &PyRuntimeAPI::memcpy_async,
            py::arg("dst"),
            py::arg("src"),
            py::arg("size"),
            py::arg("kind"),
            py::arg("stream"),
            py::call_guard<py::gil_scoped_release>());
}

void bind_tensor(py::module_ &m) {
    py::class_<PyTensor, std::shared_ptr<PyTensor>>(m, "Tensor")
        .def(
            py::init(&PyTensor::create),
            py::arg("shape") = py::none(),
            py::arg("dtype") = WGINFER_DTYPE_F32,
            py::arg("device") = WGINFER_DEVICE_CPU,
            py::arg("device_id") = 0)
        .def("shape", &PyTensor::shape)
        .def("strides", &PyTensor::strides)
        .def("ndim", &PyTensor::ndim)
        .def("dtype", &PyTensor::dtype)
        .def("device_type", &PyTensor::device_type)
        .def("device_id", &PyTensor::device_id)
        .def("data_ptr", &PyTensor::data_ptr)
        .def("debug", &PyTensor::debug)
        .def("load", &PyTensor::load, py::arg("src"), py::call_guard<py::gil_scoped_release>())
        .def("is_contiguous", &PyTensor::is_contiguous)
        .def("contiguous", &PyTensor::contiguous, py::arg("stream") = 0,
             py::call_guard<py::gil_scoped_release>(),
             "Share a contiguous view or materialize it on the supplied stream.")
        .def("numel", &PyTensor::numel)
        .def("view", &PyTensor::view)
        .def("permute", &PyTensor::permute)
        .def("slice", &PyTensor::slice, py::arg("dim"), py::arg("start"), py::arg("end"))
        .def("__dlpack__", &PyTensor::dlpack,
             py::arg("stream") = py::none(),
             py::arg("max_version") = py::none(),
             py::arg("dl_device") = py::none(),
             py::arg("copy") = py::none())
        .def("__dlpack_device__", &PyTensor::dlpack_device)
        .def_static("from_dlpack", &PyTensor::from_dlpack, py::arg("obj"))
        .def("__repr__", [](const PyTensor &self) {
            return "<Tensor shape=" + py::repr(self.shape()).cast<std::string>() + ">";
        });
}

void bind_ops(py::module_ &m) {
    py::class_<PyOps>(m, "Ops")
        .def_static("add", &PyOps::add,
                    py::arg("c").none(false),
                    py::arg("a").none(false),
                    py::arg("b").none(false),
                    py::arg("stream") = 0,
                    py::call_guard<py::gil_scoped_release>(),
                    "Add on the tensors' device stream (0 selects the default). "
                    "For each input, c must cover the same bytes or be disjoint. "
                    "Keep buffers and stream alive until completion.")
        .def_static("argmax", &PyOps::argmax,
                    py::arg("max_idx").none(false),
                    py::arg("max_val").none(false),
                    py::arg("vals").none(false),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("embedding", &PyOps::embedding,
                    py::arg("out").none(false),
                    py::arg("index").none(false),
                    py::arg("weight").none(false),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("linear", &PyOps::linear,
                    py::arg("out").none(false),
                    py::arg("inp").none(false),
                    py::arg("weight").none(false),
                    py::arg("bias") = py::none(),
                    py::arg("stream") = 0,
                    py::call_guard<py::gil_scoped_release>(),
                    "Run Linear on the tensors' device stream (0 selects the default). "
                    "Keep buffers and stream alive until completion.")
        .def_static(
            "linear_attention",
            &PyOps::linear_attention,
            py::arg("out").none(false),
            py::arg("q").none(false),
            py::arg("k").none(false),
            py::arg("v").none(false),
            py::arg("g").none(false),
            py::arg("beta").none(false),
            py::arg("initial_state") = py::none(),
            py::arg("final_state") = py::none(),
            py::call_guard<py::gil_scoped_release>())
        .def_static("causal_conv1d", &PyOps::causal_conv1d,
                    py::arg("out").none(false),
                    py::arg("inp").none(false),
                    py::arg("weight").none(false),
                    py::call_guard<py::gil_scoped_release>())
        .def_static(
            "gated_rms_norm",
            &PyOps::gated_rms_norm,
            py::arg("out").none(false),
            py::arg("inp").none(false),
            py::arg("gate").none(false),
            py::arg("weight").none(false),
            py::arg("eps"),
            py::call_guard<py::gil_scoped_release>())
        .def_static("rearrange", &PyOps::rearrange,
                    py::arg("out").none(false),
                    py::arg("inp").none(false),
                    py::arg("stream") = 0,
                    py::call_guard<py::gil_scoped_release>())
        .def_static("rms_norm", &PyOps::rms_norm,
                    py::arg("out").none(false),
                    py::arg("inp").none(false),
                    py::arg("weight").none(false),
                    py::arg("eps"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("rope", &PyOps::rope,
                    py::arg("out").none(false),
                    py::arg("inp").none(false),
                    py::arg("pos_ids").none(false),
                    py::arg("theta"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("split_qkv_rope", [](const PyTensor &q, const PyTensor &k, const PyTensor &v,
                                         const PyTensor &packed, const PyTensor &pos, float theta) {
            ops::split_qkv_rope(q.tensor(), k.tensor(), v.tensor(), packed.tensor(), pos.tensor(), theta);
        },
                    py::arg("q").none(false),
                    py::arg("k").none(false),
                    py::arg("v").none(false),
                    py::arg("packed").none(false),
                    py::arg("pos_ids").none(false),
                    py::arg("theta"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static(
            "self_attention",
            &PyOps::self_attention,
            py::arg("attn_val").none(false),
            py::arg("q").none(false),
            py::arg("k").none(false),
            py::arg("v").none(false),
            py::arg("scale"),
                    py::call_guard<py::gil_scoped_release>())
        .def_static("swiglu", &PyOps::swiglu,
                    py::arg("out").none(false),
                    py::arg("gate").none(false),
                    py::arg("up").none(false),
                    py::call_guard<py::gil_scoped_release>(),
                    "Write silu(gate) * up to out. For each input, out must cover the same bytes or be disjoint.");
}

} // namespace

void bind_core(py::module_ &m) {
    bind_enums(m);
    bind_runtime(m);
    bind_tensor(m);
    bind_workspace(m);
    bind_ops(m);
}

} // namespace wginfer::pybind
