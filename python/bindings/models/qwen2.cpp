#include "bindings.hpp"
#include "../core/core.hpp"

#include <pybind11/stl.h>

#include "models/qwen2/model.hpp"

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace qwen2 = wginfer::models::qwen2;

namespace wginfer::pybind {

namespace {

void assign_global_weight(
    qwen2::ModelWeights &weights,
    const std::string &name,
    const wginfer::tensor_t &tensor) {
    if (name == "in_embed") {
        weights.in_embed = tensor;
        return;
    }
    if (name == "out_embed") {
        weights.out_embed = tensor;
        return;
    }
    if (name == "out_norm_w") {
        weights.out_norm_w = tensor;
        return;
    }
    throw std::invalid_argument("Unknown global Qwen2 weight: " + name);
}

void assign_layer_weight(
    qwen2::ModelWeights &weights,
    const std::string &name,
    size_t layer_idx,
    const wginfer::tensor_t &tensor) {
    if (name == "attn_norm_w") {
        weights.attn_norm_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_q_w") {
        weights.attn_q_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_q_b") {
        weights.attn_q_b.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_k_w") {
        weights.attn_k_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_k_b") {
        weights.attn_k_b.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_v_w") {
        weights.attn_v_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_v_b") {
        weights.attn_v_b.at(layer_idx) = tensor;
        return;
    }
    if (name == "attn_o_w") {
        weights.attn_o_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "mlp_norm_w") {
        weights.mlp_norm_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "mlp_gate_w") {
        weights.mlp_gate_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "mlp_up_w") {
        weights.mlp_up_w.at(layer_idx) = tensor;
        return;
    }
    if (name == "mlp_down_w") {
        weights.mlp_down_w.at(layer_idx) = tensor;
        return;
    }
    throw std::invalid_argument("Unknown per-layer Qwen2 weight: " + name);
}

py::dict cache_stats(const qwen2::KVCacheStats &stats) {
    py::dict result;
    result["cached_tokens"] = stats.cached_tokens;
    result["reserved_bytes"] = stats.reserved_bytes;
    return result;
}

constexpr char cache_stats_doc[] =
    "Return cached tokens for this sequence and reserved K/V bytes for its pool or continuous cache.";

class PyQwen2Model {
public:
    PyQwen2Model(const qwen2::ModelMeta &meta, wginferDeviceType_t device, int device_id,
                 std::optional<size_t> page_size, size_t pool_pages)
        : model_(std::make_unique<qwen2::Model>(meta, device, device_id, page_size, pool_pages)) {
    }

    const qwen2::ModelMeta &meta() const {
        return model_->meta();
    }

    void reset_cache() const {
        model_->reset_cache();
    }

    py::dict kv_cache_stats() const {
        return cache_stats(model_->kv_cache_stats());
    }

    py::dict kv_pool_stats() const {
        const auto *pool = model_->kv_pool();
        py::dict stats;
        stats["page_size"] = pool ? pool->pageSize() : 0;
        stats["total_pages"] = pool ? pool->numPages() : 0;
        stats["free_pages"] = pool ? pool->freePages() : 0;
        stats["reserved_bytes"] = pool ? pool->reservedBytes() : 0;
        return stats;
    }

    std::unique_ptr<qwen2::Request> create_request() { return model_->create_request(); }

    void set_weight(const std::string &name, const std::shared_ptr<PyTensor> &tensor) {
        if (!tensor) {
            throw std::invalid_argument("tensor must not be None");
        }
        assign_global_weight(model_->weights(), name, tensor->tensor());
    }

    void set_layer_weight(const std::string &name, size_t layer_idx, const std::shared_ptr<PyTensor> &tensor) {
        if (!tensor) {
            throw std::invalid_argument("tensor must not be None");
        }
        if (layer_idx >= model_->meta().nlayer) {
            throw std::out_of_range("Qwen2 layer_idx out of range");
        }
        assign_layer_weight(model_->weights(), name, layer_idx, tensor->tensor());
    }

    int64_t infer(
        const std::vector<int64_t> &token_ids,
        int top_k,
        float top_p,
        float temperature) const {
        return model_->infer(
            token_ids.data(),
            token_ids.size(),
            top_k,
            top_p,
            temperature);
    }

private:
    std::unique_ptr<qwen2::Model> model_;
};

} // namespace

void bind_qwen2(py::module_ &m) {
    py::class_<qwen2::ModelMeta>(m, "Qwen2Meta")
        .def(py::init<>())
        .def_readwrite("dtype", &qwen2::ModelMeta::dtype)
        .def_readwrite("nlayer", &qwen2::ModelMeta::nlayer)
        .def_readwrite("hs", &qwen2::ModelMeta::hs)
        .def_readwrite("nh", &qwen2::ModelMeta::nh)
        .def_readwrite("nkvh", &qwen2::ModelMeta::nkvh)
        .def_readwrite("dh", &qwen2::ModelMeta::dh)
        .def_readwrite("di", &qwen2::ModelMeta::di)
        .def_readwrite("maxseq", &qwen2::ModelMeta::maxseq)
        .def_readwrite("voc", &qwen2::ModelMeta::voc)
        .def_readwrite("epsilon", &qwen2::ModelMeta::epsilon)
        .def_readwrite("theta", &qwen2::ModelMeta::theta)
        .def_readwrite("end_token", &qwen2::ModelMeta::end_token);

    py::class_<qwen2::Request>(m, "Qwen2Request")
        .def("infer", [](qwen2::Request &request, const std::vector<int64_t> &tokens, int top_k,
                         float top_p, float temperature) {
            return request.infer(tokens.data(), tokens.size(), top_k, top_p, temperature);
        }, py::arg("token_ids"), py::arg("top_k") = 1, py::arg("top_p") = 1.f, py::arg("temperature") = 1.f,
            py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("page_ids", &qwen2::Request::page_ids, "Physical page IDs in sequence order.")
        .def("reset_cache", &qwen2::Request::reset_cache, py::call_guard<py::gil_scoped_release>())
        .def("kv_cache_stats", [](const qwen2::Request &request) { return cache_stats(request.kv_cache_stats()); }, cache_stats_doc);

    py::class_<PyQwen2Model>(m, "Qwen2Model")
        .def(
            py::init<const qwen2::ModelMeta &, wginferDeviceType_t, int, std::optional<size_t>, size_t>(),
            py::arg("meta"),
            py::arg("device"),
            py::arg("device_id") = 0, py::arg("kv_page_size") = py::none(), py::arg("kv_pool_pages") = 0)
        .def("meta", &PyQwen2Model::meta, py::return_value_policy::reference_internal)
        .def("create_request", &PyQwen2Model::create_request, py::keep_alive<0, 1>())
        .def("reset_cache", &PyQwen2Model::reset_cache, py::call_guard<py::gil_scoped_release>())
        .def("kv_pool_stats", &PyQwen2Model::kv_pool_stats, "Return tokens per page, total and free pages, and K/V bytes reserved by the model pool.")
        .def("kv_cache_stats", &PyQwen2Model::kv_cache_stats, cache_stats_doc)
        .def("set_weight", &PyQwen2Model::set_weight, py::arg("name"), py::arg("tensor").none(false))
        .def("set_layer_weight", &PyQwen2Model::set_layer_weight, py::arg("name"), py::arg("layer_idx"), py::arg("tensor").none(false))
        .def(
            "infer",
            &PyQwen2Model::infer,
            py::arg("token_ids"),
            py::arg("top_k") = 1,
            py::arg("top_p") = 1.0f,
            py::arg("temperature") = 1.0f,
            py::call_guard<py::gil_scoped_release>());
}

} // namespace wginfer::pybind
