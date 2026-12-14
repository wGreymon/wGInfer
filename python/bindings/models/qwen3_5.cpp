#include "bindings.hpp"
#include "../core/core.hpp"

#include <pybind11/stl.h>

#include "models/qwen3_5/model.hpp"

#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;
namespace qwen3_5 = wginfer::models::qwen3_5;

namespace wginfer::pybind {

namespace {

class PyQwen3_5Model {
public:
    PyQwen3_5Model(
        const qwen3_5::ModelMeta &meta,
        const std::vector<qwen3_5::LayerType> &layer_types,
        wginferDeviceType_t device,
        int device_id)
        : model_(std::make_unique<qwen3_5::Model>(meta, layer_types, device, device_id)) {
    }

    const qwen3_5::ModelMeta &meta() const {
        return model_->meta();
    }

    const std::vector<qwen3_5::LayerType> &layer_types() const {
        return model_->layerTypes();
    }

    void reset_cache() const {
        model_->reset_cache();
    }

    size_t cache_len() const {
        return model_->cacheLen();
    }

    int64_t rope_delta() const {
        return model_->ropeDelta();
    }

    void set_weight(const std::string &name, const std::shared_ptr<PyTensor> &tensor) {
        if (!tensor) {
            throw std::invalid_argument("tensor must not be None");
        }
        model_->setWeight(name, tensor->tensor());
    }

    void set_layer_weight(const std::string &name, size_t layer_idx, const std::shared_ptr<PyTensor> &tensor) {
        if (!tensor) {
            throw std::invalid_argument("tensor must not be None");
        }
        model_->setLayerWeight(name, layer_idx, tensor->tensor());
    }

    int64_t infer(
        const std::vector<int64_t> &token_ids,
        int top_k,
        float top_p,
        float temperature) {
        return model_->infer(token_ids.data(), token_ids.size(), top_k, top_p, temperature);
    }

    std::shared_ptr<PyTensor> forward_logits(const std::vector<int64_t> &token_ids) {
        return std::make_shared<PyTensor>(model_->forwardLogits(token_ids.data(), token_ids.size()));
    }

    std::shared_ptr<PyTensor> forward_logits_embeds(
        const std::shared_ptr<PyTensor> &inputs_embeds,
        const std::optional<std::vector<int64_t>> &position_ids,
        int64_t rope_delta) {
        if (!inputs_embeds) {
            throw std::invalid_argument("inputs_embeds must not be None");
        }
        const int64_t *pos_ptr = nullptr;
        size_t pos_len = 0;
        if (position_ids.has_value()) {
            if (position_ids->empty()) {
                throw std::invalid_argument("position_ids must not be empty when provided");
            }
            pos_ptr = position_ids->data();
            pos_len = position_ids->size();
        }
        return std::make_shared<PyTensor>(
            model_->forwardLogitsEmbeds(inputs_embeds->tensor(), pos_ptr, pos_len, rope_delta));
    }

    int64_t infer_embeds(
        const std::shared_ptr<PyTensor> &inputs_embeds,
        const std::optional<std::vector<int64_t>> &position_ids,
        int64_t rope_delta,
        int top_k,
        float top_p,
        float temperature) {
        if (!inputs_embeds) {
            throw std::invalid_argument("inputs_embeds must not be None");
        }
        const int64_t *pos_ptr = nullptr;
        size_t pos_len = 0;
        if (position_ids.has_value()) {
            if (position_ids->empty()) {
                throw std::invalid_argument("position_ids must not be empty when provided");
            }
            pos_ptr = position_ids->data();
            pos_len = position_ids->size();
        }
        return model_->inferEmbeds(
            inputs_embeds->tensor(), pos_ptr, pos_len, rope_delta, top_k, top_p, temperature);
    }

private:
    std::unique_ptr<qwen3_5::Model> model_;
};

} // namespace

void bind_qwen3_5(py::module_ &m) {
    py::enum_<qwen3_5::LayerType>(m, "Qwen3_5LayerType")
        .value("LINEAR_ATTENTION", qwen3_5::LayerType::LinearAttention)
        .value("FULL_ATTENTION", qwen3_5::LayerType::FullAttention);

    py::class_<qwen3_5::ModelMeta>(m, "Qwen3_5Meta")
        .def(py::init<>())
        .def_readwrite("dtype", &qwen3_5::ModelMeta::dtype)
        .def_readwrite("nlayer", &qwen3_5::ModelMeta::nlayer)
        .def_readwrite("hs", &qwen3_5::ModelMeta::hs)
        .def_readwrite("nh", &qwen3_5::ModelMeta::nh)
        .def_readwrite("nkvh", &qwen3_5::ModelMeta::nkvh)
        .def_readwrite("dh", &qwen3_5::ModelMeta::dh)
        .def_readwrite("di", &qwen3_5::ModelMeta::di)
        .def_readwrite("maxseq", &qwen3_5::ModelMeta::maxseq)
        .def_readwrite("voc", &qwen3_5::ModelMeta::voc)
        .def_readwrite("epsilon", &qwen3_5::ModelMeta::epsilon)
        .def_readwrite("theta", &qwen3_5::ModelMeta::theta)
        .def_readwrite("end_token", &qwen3_5::ModelMeta::end_token)
        .def_readwrite("tie_word_embeddings", &qwen3_5::ModelMeta::tie_word_embeddings)
        .def_readwrite("full_attention_interval", &qwen3_5::ModelMeta::full_attention_interval)
        .def_readwrite("linear_num_key_heads", &qwen3_5::ModelMeta::linear_num_key_heads)
        .def_readwrite("linear_num_value_heads", &qwen3_5::ModelMeta::linear_num_value_heads)
        .def_readwrite("linear_key_head_dim", &qwen3_5::ModelMeta::linear_key_head_dim)
        .def_readwrite("linear_value_head_dim", &qwen3_5::ModelMeta::linear_value_head_dim)
        .def_readwrite("linear_conv_kernel_dim", &qwen3_5::ModelMeta::linear_conv_kernel_dim)
        .def_readwrite("partial_rotary_factor", &qwen3_5::ModelMeta::partial_rotary_factor)
        .def_readwrite("mrope_interleaved", &qwen3_5::ModelMeta::mrope_interleaved)
        .def_readwrite("mrope_section_t", &qwen3_5::ModelMeta::mrope_section_t)
        .def_readwrite("mrope_section_h", &qwen3_5::ModelMeta::mrope_section_h)
        .def_readwrite("mrope_section_w", &qwen3_5::ModelMeta::mrope_section_w);

    py::class_<PyQwen3_5Model>(m, "Qwen3_5Model")
        .def(
            py::init<const qwen3_5::ModelMeta &, const std::vector<qwen3_5::LayerType> &, wginferDeviceType_t, int>(),
            py::arg("meta"),
            py::arg("layer_types"),
            py::arg("device"),
            py::arg("device_id") = 0)
        .def("meta", &PyQwen3_5Model::meta, py::return_value_policy::reference_internal)
        .def("layer_types", &PyQwen3_5Model::layer_types, py::return_value_policy::reference_internal)
        .def("reset_cache", &PyQwen3_5Model::reset_cache, py::call_guard<py::gil_scoped_release>())
        .def("cache_len", &PyQwen3_5Model::cache_len)
        .def("rope_delta", &PyQwen3_5Model::rope_delta)
        .def("set_weight", &PyQwen3_5Model::set_weight, py::arg("name"), py::arg("tensor").none(false))
        .def("set_layer_weight", &PyQwen3_5Model::set_layer_weight, py::arg("name"), py::arg("layer_idx"), py::arg("tensor").none(false))
        .def("forward_logits", &PyQwen3_5Model::forward_logits, py::arg("token_ids"),
             py::call_guard<py::gil_scoped_release>())
        .def(
            "forward_logits_embeds",
            &PyQwen3_5Model::forward_logits_embeds,
            py::arg("inputs_embeds").none(false),
            py::arg("position_ids") = py::none(),
            py::arg("rope_delta") = 0,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "infer",
            &PyQwen3_5Model::infer,
            py::arg("token_ids"),
            py::arg("top_k") = 1,
            py::arg("top_p") = 1.0f,
            py::arg("temperature") = 1.0f,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "infer_embeds",
            &PyQwen3_5Model::infer_embeds,
            py::arg("inputs_embeds").none(false),
            py::arg("position_ids") = py::none(),
            py::arg("rope_delta") = 0,
            py::arg("top_k") = 1,
            py::arg("top_p") = 1.0f,
            py::arg("temperature") = 1.0f,
            py::call_guard<py::gil_scoped_release>());
}

} // namespace wginfer::pybind
