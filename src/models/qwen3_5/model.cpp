#include "model.hpp"
#include "../common/sampling.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../utils.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/qwen3_5_ops_nvidia.cuh"
#include "nvidia/vision_ops_nvidia.cuh"
#include "../../ops/argmax/nvidia/argmax_nvidia.cuh"
#include "../../ops/gated_rms_norm/nvidia/gated_rms_norm_nvidia.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace wginfer::models::qwen3_5 {

namespace {

bool is_supported_layer_type(LayerType layer_type) {
    return layer_type == LayerType::LinearAttention || layer_type == LayerType::FullAttention;
}

size_t mrope_dim_for_freq(
    size_t j,
    size_t sec_t,
    size_t sec_h,
    size_t sec_w,
    bool interleaved) {
    if (interleaved) {
        const size_t mod = j % 3;
        if (mod == 1 && j < sec_h * 3) {
            return 1;
        }
        if (mod == 2 && j < sec_w * 3) {
            return 2;
        }
        return 0;
    }
    if (j < sec_t) {
        return 0;
    }
    if (j < sec_t + sec_h) {
        return 1;
    }
    return 2;
}

template <typename T>
void apply_mrope_partial_cpu_impl(
    T *out,
    const T *in,
    const int64_t *pos_3d,
    size_t seqlen,
    size_t nhead,
    size_t head_dim,
    size_t rotary_dim,
    float theta,
    size_t sec_t,
    size_t sec_h,
    size_t sec_w,
    bool interleaved) {
    const size_t half = rotary_dim / 2;
    const size_t total = seqlen * nhead;
    for (size_t idx = 0; idx < total; ++idx) {
        const size_t seq = idx / nhead;
        const size_t base = idx * head_dim;
        const float pos_t = static_cast<float>(pos_3d[seq]);
        const float pos_h = static_cast<float>(pos_3d[seqlen + seq]);
        const float pos_w = static_cast<float>(pos_3d[2 * seqlen + seq]);
        for (size_t j = 0; j < half; ++j) {
            const size_t dim_idx = mrope_dim_for_freq(j, sec_t, sec_h, sec_w, interleaved);
            const float pos = (dim_idx == 1) ? pos_h : ((dim_idx == 2) ? pos_w : pos_t);
            const float exponent = (2.0f * static_cast<float>(j)) / static_cast<float>(rotary_dim);
            const float phi = pos / std::pow(theta, exponent);
            const float sinv = std::sin(phi);
            const float cosv = std::cos(phi);
            const float a = wginfer::utils::cast<float>(in[base + j]);
            const float b = wginfer::utils::cast<float>(in[base + j + half]);
            out[base + j] = wginfer::utils::cast<T>(a * cosv - b * sinv);
            out[base + j + half] = wginfer::utils::cast<T>(b * cosv + a * sinv);
        }
        for (size_t j = rotary_dim; j < head_dim; ++j) {
            out[base + j] = in[base + j];
        }
    }
}

void apply_mrope_partial_cpu(
    tensor_t out,
    tensor_t in,
    const int64_t *pos_3d,
    size_t seqlen,
    size_t nhead,
    size_t head_dim,
    size_t rotary_dim,
    float theta,
    size_t sec_t,
    size_t sec_h,
    size_t sec_w,
    bool interleaved) {
    switch (in->dtype()) {
    case WGINFER_DTYPE_F32:
        apply_mrope_partial_cpu_impl(
            reinterpret_cast<float *>(out->data()),
            reinterpret_cast<const float *>(in->data()),
            pos_3d, seqlen, nhead, head_dim, rotary_dim, theta,
            sec_t, sec_h, sec_w, interleaved);
        break;
    case WGINFER_DTYPE_F16:
        apply_mrope_partial_cpu_impl(
            reinterpret_cast<wginfer::fp16_t *>(out->data()),
            reinterpret_cast<const wginfer::fp16_t *>(in->data()),
            pos_3d, seqlen, nhead, head_dim, rotary_dim, theta,
            sec_t, sec_h, sec_w, interleaved);
        break;
    case WGINFER_DTYPE_BF16:
        apply_mrope_partial_cpu_impl(
            reinterpret_cast<wginfer::bf16_t *>(out->data()),
            reinterpret_cast<const wginfer::bf16_t *>(in->data()),
            pos_3d, seqlen, nhead, head_dim, rotary_dim, theta,
            sec_t, sec_h, sec_w, interleaved);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(in->dtype());
    }
}

} // namespace

Model::Model(
    const ModelMeta &meta,
    const std::vector<LayerType> &layer_types,
    wginferDeviceType_t device_type,
    int device_id)
    : _meta(meta),
      _layer_types(layer_types),
      _device_type(device_type),
      _device_id(device_id),
      _cache_len(0),
      _rope_delta(0),
      _full_k_cache(meta.nlayer),
      _full_v_cache(meta.nlayer),
      _full_cache_capacity(meta.nlayer, 0),
      _linear_recurrent_state(meta.nlayer),
      _linear_qkv_history_gpu(meta.nlayer),
      _linear_qkv_history_rows(meta.nlayer, 0) {
    CHECK_ARGUMENT(_meta.nlayer == _layer_types.size(), "Qwen3.5 layer_types size must match nlayer");
    for (LayerType layer_type : _layer_types) {
        CHECK_ARGUMENT(is_supported_layer_type(layer_type), "Qwen3.5 layer_types contains an unsupported value");
    }

    _weights.attn_norm_w.resize(_meta.nlayer);
    _weights.mlp_norm_w.resize(_meta.nlayer);
    _weights.mlp_gate_w.resize(_meta.nlayer);
    _weights.mlp_up_w.resize(_meta.nlayer);
    _weights.mlp_down_w.resize(_meta.nlayer);

    _weights.full_attn_q_w.resize(_meta.nlayer);
    _weights.full_attn_k_w.resize(_meta.nlayer);
    _weights.full_attn_v_w.resize(_meta.nlayer);
    _weights.full_attn_o_w.resize(_meta.nlayer);
    _weights.full_attn_q_norm_w.resize(_meta.nlayer);
    _weights.full_attn_k_norm_w.resize(_meta.nlayer);

    _weights.linear_attn_qkv_w.resize(_meta.nlayer);
    _weights.linear_attn_z_w.resize(_meta.nlayer);
    _weights.linear_attn_o_w.resize(_meta.nlayer);
    _weights.linear_attn_a_w.resize(_meta.nlayer);
    _weights.linear_attn_b_w.resize(_meta.nlayer);
    _weights.linear_attn_norm_w.resize(_meta.nlayer);
    _weights.linear_attn_dt_bias.resize(_meta.nlayer);
    _weights.linear_attn_a_log.resize(_meta.nlayer);
    _weights.linear_attn_conv_w.resize(_meta.nlayer);

#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        _decode_graph = create_nvidia_decode_graph(_device_id);
    }
#endif
}

tensor_t Model::makeTensor(const std::vector<size_t> &shape, wginferDataType_t dtype) const {
    return Tensor::create(shape, dtype, _device_type, _device_id);
}

tensor_t Model::scratch(TensorBuffer &buffer, const std::vector<size_t> &shape, wginferDataType_t dtype) const {
    return buffer.get(shape, dtype, _device_type, _device_id);
}

std::vector<float> Model::tensorToHostF32(tensor_t tensor) const {
    ASSERT(tensor != nullptr, "tensorToHostF32: tensor must not be null");
    wginfer::core::context().setDevice(_device_type, _device_id);
    const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
    return models::tensor_to_host_f32(tensor, api);
}

tensor_t Model::hostF32ToTensor(
    const std::vector<float> &values,
    const std::vector<size_t> &shape,
    wginferDataType_t dtype) const {
    tensor_t tensor = makeTensor(shape, dtype);
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        tensor->load(values.data());
        return tensor;
    case WGINFER_DTYPE_F16: {
        std::vector<wginfer::fp16_t> tmp(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            tmp[i] = wginfer::utils::cast<wginfer::fp16_t>(values[i]);
        }
        tensor->load(tmp.data());
        return tensor;
    }
    case WGINFER_DTYPE_BF16: {
        std::vector<wginfer::bf16_t> tmp(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            tmp[i] = wginfer::utils::cast<wginfer::bf16_t>(values[i]);
        }
        tensor->load(tmp.data());
        return tensor;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

LinearProjectedTensors Model::projectLinearAttentionInputs(tensor_t x_norm, size_t seqlen, size_t layer_idx) const {
    const size_t key_dim = _meta.linear_num_key_heads * _meta.linear_key_head_dim;
    const size_t value_dim = _meta.linear_num_value_heads * _meta.linear_value_head_dim;
    const size_t qkv_dim = key_dim * 2 + value_dim;

    tensor_t qkv = scratch(_buf_scratch_a, {seqlen, qkv_dim}, _meta.dtype);
    tensor_t z = scratch(_buf_scratch_c, {seqlen, value_dim}, _meta.dtype);
    tensor_t a = scratch(_buf_lin_a, {seqlen, _meta.linear_num_value_heads}, _meta.dtype);
    tensor_t b = scratch(_buf_lin_b, {seqlen, _meta.linear_num_value_heads}, _meta.dtype);
    ops::linear(qkv, x_norm, _weights.linear_attn_qkv_w[layer_idx], nullptr);
    ops::linear(z, x_norm, _weights.linear_attn_z_w[layer_idx], nullptr);
    ops::linear(a, x_norm, _weights.linear_attn_a_w[layer_idx], nullptr);
    ops::linear(b, x_norm, _weights.linear_attn_b_w[layer_idx], nullptr);
    return {
        qkv,
        z,
        a,
        b,
    };
}

FullProjectedTensors Model::projectFullAttentionInputs(tensor_t x_norm, size_t seqlen, size_t layer_idx) const {
    tensor_t q_proj = scratch(_buf_scratch_a, {seqlen, _meta.nh * _meta.dh * 2}, _meta.dtype);
    tensor_t k_proj = scratch(_buf_scratch_g, {seqlen, _meta.nkvh * _meta.dh}, _meta.dtype);
    tensor_t v_proj = scratch(_buf_scratch_h, {seqlen, _meta.nkvh * _meta.dh}, _meta.dtype);
    ops::linear(q_proj, x_norm, _weights.full_attn_q_w[layer_idx], nullptr);
    ops::linear(k_proj, x_norm, _weights.full_attn_k_w[layer_idx], nullptr);
    ops::linear(v_proj, x_norm, _weights.full_attn_v_w[layer_idx], nullptr);
    return {
        q_proj,
        k_proj,
        v_proj,
    };
}

const ModelMeta &Model::meta() const {
    return _meta;
}

const std::vector<LayerType> &Model::layerTypes() const {
    return _layer_types;
}

wginferDeviceType_t Model::deviceType() const {
    return _device_type;
}

int Model::deviceId() const {
    return _device_id;
}

ModelWeights &Model::weights() {
    return _weights;
}

const ModelWeights &Model::weights() const {
    return _weights;
}

void Model::setWeight(const std::string &name, tensor_t tensor) {
    _graph_needs_sync_from_default = true;
    if (_decode_graph) {
        _decode_graph->invalidate();
    }
    if (name == "in_embed") {
        _weights.in_embed = tensor;
        if (_meta.tie_word_embeddings && !_weights.out_embed) {
            _weights.out_embed = tensor;
        }
        return;
    }
    if (name == "out_embed") {
        _weights.out_embed = tensor;
        return;
    }
    if (name == "out_norm_w") {
        _weights.out_norm_w = tensor;
        return;
    }
    throw std::invalid_argument("Unknown global Qwen3.5 weight: " + name);
}

void Model::setLayerWeight(const std::string &name, size_t layer_idx, tensor_t tensor) {
    CHECK_ARGUMENT(layer_idx < _meta.nlayer, "Qwen3.5 layer_idx out of range");
    _graph_needs_sync_from_default = true;
    if (_decode_graph) {
        _decode_graph->invalidate();
    }
    if (name == "attn_norm_w") {
        _weights.attn_norm_w.at(layer_idx) = tensor;
    } else if (name == "mlp_norm_w") {
        _weights.mlp_norm_w.at(layer_idx) = tensor;
    } else if (name == "mlp_gate_w") {
        _weights.mlp_gate_w.at(layer_idx) = tensor;
    } else if (name == "mlp_up_w") {
        _weights.mlp_up_w.at(layer_idx) = tensor;
    } else if (name == "mlp_down_w") {
        _weights.mlp_down_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_q_w") {
        _weights.full_attn_q_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_k_w") {
        _weights.full_attn_k_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_v_w") {
        _weights.full_attn_v_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_o_w") {
        _weights.full_attn_o_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_q_norm_w") {
        _weights.full_attn_q_norm_w.at(layer_idx) = tensor;
    } else if (name == "full_attn_k_norm_w") {
        _weights.full_attn_k_norm_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_qkv_w") {
        _weights.linear_attn_qkv_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_z_w") {
        _weights.linear_attn_z_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_o_w") {
        _weights.linear_attn_o_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_a_w") {
        _weights.linear_attn_a_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_b_w") {
        _weights.linear_attn_b_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_norm_w") {
        _weights.linear_attn_norm_w.at(layer_idx) = tensor;
    } else if (name == "linear_attn_dt_bias") {
        _weights.linear_attn_dt_bias.at(layer_idx) = tensor;
    } else if (name == "linear_attn_a_log") {
        _weights.linear_attn_a_log.at(layer_idx) = tensor;
    } else if (name == "linear_attn_conv_w") {
        _weights.linear_attn_conv_w.at(layer_idx) = tensor;
    } else {
        throw std::invalid_argument("Unknown per-layer Qwen3.5 weight: " + name);
    }
}

void Model::reset_cache() {
    _cache_len = 0;
    _rope_delta = 0;
    _graph_needs_sync_from_default = true;
    for (size_t i = 0; i < _meta.nlayer; ++i) {
        _linear_qkv_history_rows[i] = 0;
    }
}

size_t Model::cacheLen() const {
    return _cache_len;
}

int64_t Model::ropeDelta() const {
    return _rope_delta;
}

Model::~Model() {
    _decode_graph.reset();
    for (auto &t : _linear_qkv_history_gpu) t = nullptr;
    for (auto &t : _linear_recurrent_state) t = nullptr;
    for (auto &t : _full_k_cache) t = nullptr;
    for (auto &t : _full_v_cache) t = nullptr;
}

tensor_t Model::forwardLogits(const int64_t *token_ids, size_t ntoken) {
    CHECK_ARGUMENT(token_ids != nullptr, "Qwen3.5 forwardLogits: token_ids must not be null");
    CHECK_ARGUMENT(ntoken > 0, "Qwen3.5 forwardLogits: ntoken must be positive");
    reset_cache();
    tensor_t logits = prefillLogits(token_ids, ntoken, ntoken);
    _cache_len = ntoken;
    _rope_delta = 0;
    return logits;
}

tensor_t Model::forwardLogitsEmbeds(
    tensor_t inputs_embeds,
    const int64_t *position_ids_3d,
    size_t position_ids_len,
    int64_t rope_delta) {
    reset_cache();
    tensor_t logits = prefillLogitsEmbeds(
        inputs_embeds,
        inputs_embeds ? inputs_embeds->shape()[0] : 0,
        position_ids_3d,
        position_ids_len);
    _cache_len = inputs_embeds->shape()[0];
    _rope_delta = rope_delta;
    return logits;
}

void Model::appendToCache(tensor_t cache, tensor_t values, size_t start_pos) const {
    ASSERT(cache != nullptr && values != nullptr, "appendToCache: tensors must not be null");
    CHECK_ARGUMENT(values->shape()[0] + start_pos <= cache->shape()[0], "appendToCache: cache overflow");

    size_t row_elems = 1;
    for (size_t dim = 1; dim < values->shape().size(); ++dim) {
        row_elems *= values->shape()[dim];
    }
    const size_t row_bytes = row_elems * values->elementSize();
    const size_t total_bytes = values->numel() * values->elementSize();

    wginfer::core::context().setDevice(_device_type, _device_id);
    const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
    api->memcpy_sync(
        cache->data() + start_pos * row_bytes,
        values->data(),
        total_bytes,
        (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2D);
}

void Model::ensureFullAttentionCacheCapacity(
    size_t layer_idx,
    size_t required_rows,
    size_t preserved_rows) {
    CHECK_ARGUMENT(layer_idx < _meta.nlayer, "ensureFullAttentionCacheCapacity: layer_idx out of range");
    CHECK_ARGUMENT(required_rows <= _meta.maxseq, "ensureFullAttentionCacheCapacity: cache overflow");
    CHECK_ARGUMENT(preserved_rows <= required_rows, "ensureFullAttentionCacheCapacity: invalid preserved rows");

    const size_t old_capacity = _full_cache_capacity[layer_idx];
    if (old_capacity >= required_rows) {
        return;
    }

    size_t new_capacity = old_capacity == 0
        ? std::min(_meta.maxseq, std::max<size_t>(required_rows, 64))
        : old_capacity;
    while (new_capacity < required_rows) {
        const size_t doubled = new_capacity > _meta.maxseq / 2
            ? _meta.maxseq
            : new_capacity * 2;
        CHECK_ARGUMENT(doubled > new_capacity, "ensureFullAttentionCacheCapacity: cannot grow cache");
        new_capacity = doubled;
    }

    tensor_t new_k_cache = makeTensor({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);
    tensor_t new_v_cache = makeTensor({new_capacity, _meta.nkvh, _meta.dh}, _meta.dtype);

    if (preserved_rows > 0) {
        ASSERT(_full_k_cache[layer_idx] != nullptr && _full_v_cache[layer_idx] != nullptr,
               "ensureFullAttentionCacheCapacity: missing source cache");
        CHECK_ARGUMENT(preserved_rows <= old_capacity,
                       "ensureFullAttentionCacheCapacity: preserved rows exceed old capacity");

        const size_t row_bytes = _meta.nkvh * _meta.dh * new_k_cache->elementSize();
        const size_t copy_bytes = preserved_rows * row_bytes;
        wginfer::core::context().setDevice(_device_type, _device_id);
        const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
        const wginferMemcpyKind_t copy_kind =
            (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2D;
        api->memcpy_sync(new_k_cache->data(), _full_k_cache[layer_idx]->data(), copy_bytes, copy_kind);
        api->memcpy_sync(new_v_cache->data(), _full_v_cache[layer_idx]->data(), copy_bytes, copy_kind);
    }

    _full_k_cache[layer_idx] = std::move(new_k_cache);
    _full_v_cache[layer_idx] = std::move(new_v_cache);
    _full_cache_capacity[layer_idx] = new_capacity;
    _graph_needs_sync_from_default = true;
}

LinearPreparedTensors Model::prepareLinearInputs(
    tensor_t mixed_qkv,
    tensor_t z,
    tensor_t a,
    tensor_t b,
    size_t seqlen,
    size_t layer_idx) const {
    const ModelMeta &meta = _meta;
    tensor_t q = scratch(_buf_scratch_d, {seqlen, meta.linear_num_value_heads, meta.linear_key_head_dim}, meta.dtype);
    tensor_t k = scratch(_buf_scratch_e, {seqlen, meta.linear_num_value_heads, meta.linear_key_head_dim}, meta.dtype);
    tensor_t v = scratch(_buf_scratch_f, {seqlen, meta.linear_num_value_heads, meta.linear_value_head_dim}, meta.dtype);
    const float q_scale = meta.linear_key_head_dim == 0
        ? 1.0f
        : std::pow(static_cast<float>(meta.linear_key_head_dim), -0.5f);
    ops::linear_attn_qkv_prepare(
        q,
        k,
        v,
        mixed_qkv,
        meta.linear_num_key_heads,
        1e-6f,
        q_scale);

    tensor_t g = scratch(_buf_lin_g, {seqlen, meta.linear_num_value_heads}, WGINFER_DTYPE_F32);
    tensor_t beta = scratch(_buf_lin_beta, {seqlen, meta.linear_num_value_heads}, WGINFER_DTYPE_F32);
    ops::linear_attn_gates(
        g,
        beta,
        a,
        b,
        _weights.linear_attn_a_log[layer_idx],
        _weights.linear_attn_dt_bias[layer_idx]);

    return {
        q,
        k,
        v,
        z->view({seqlen * meta.linear_num_value_heads, meta.linear_value_head_dim}),
        g,
        beta,
    };
}

tensor_t Model::prefillLinearAttentionLayer(tensor_t x_norm, size_t layer_idx) {
    const size_t seqlen = x_norm->shape()[0];
    const size_t key_dim = _meta.linear_num_key_heads * _meta.linear_key_head_dim;
    const size_t value_dim = _meta.linear_num_value_heads * _meta.linear_value_head_dim;
    const size_t qkv_dim = key_dim * 2 + value_dim;
    LinearProjectedTensors projected;
#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        if (tensor_t packed_w = Tensor::joinRows({
                _weights.linear_attn_qkv_w[layer_idx],
                _weights.linear_attn_z_w[layer_idx],
                _weights.linear_attn_a_w[layer_idx],
                _weights.linear_attn_b_w[layer_idx]})) {
            const size_t total_dim = qkv_dim + value_dim + 2 * _meta.linear_num_value_heads;
            tensor_t packed = scratch(_buf_scratch_g, {seqlen, total_dim}, _meta.dtype);
            ops::linear(packed, x_norm, packed_w, nullptr);

            const size_t keep = (_meta.linear_conv_kernel_dim > 0) ? (_meta.linear_conv_kernel_dim - 1) : 0;
            std::byte *conv_state_ptr = nullptr;
            if (keep > 0) {
                if (!_linear_qkv_history_gpu[layer_idx] ||
                    _linear_qkv_history_gpu[layer_idx]->shape()[0] != keep ||
                    _linear_qkv_history_gpu[layer_idx]->shape()[1] != qkv_dim) {
                    _linear_qkv_history_gpu[layer_idx] = makeTensor({keep, qkv_dim}, _meta.dtype);
                }
                conv_state_ptr = _linear_qkv_history_gpu[layer_idx]->data();
                _linear_qkv_history_rows[layer_idx] = keep;
            } else {
                _linear_qkv_history_rows[layer_idx] = 0;
            }

            tensor_t q = scratch(_buf_scratch_d, {seqlen, _meta.linear_num_value_heads, _meta.linear_key_head_dim}, _meta.dtype);
            tensor_t k = scratch(_buf_scratch_e, {seqlen, _meta.linear_num_value_heads, _meta.linear_key_head_dim}, _meta.dtype);
            tensor_t v = scratch(_buf_scratch_f, {seqlen, _meta.linear_num_value_heads, _meta.linear_value_head_dim}, _meta.dtype);
            tensor_t g = scratch(_buf_lin_g, {seqlen, _meta.linear_num_value_heads}, WGINFER_DTYPE_F32);
            tensor_t beta = scratch(_buf_lin_beta, {seqlen, _meta.linear_num_value_heads}, WGINFER_DTYPE_F32);

            const float q_scale = _meta.linear_key_head_dim == 0
                ? 1.0f
                : std::pow(static_cast<float>(_meta.linear_key_head_dim), -0.5f);
            const size_t elem_size = packed->elementSize();
            const std::byte *packed_ptr = packed->data();
            wginfer::core::context().setDevice(_device_type, _device_id);
            nvidia::linear_attn_prefill_prep(
                q->data(),
                k->data(),
                v->data(),
                g->data(),
                beta->data(),
                conv_state_ptr,
                packed_ptr,
                packed_ptr + (qkv_dim + value_dim) * elem_size,
                packed_ptr + (qkv_dim + value_dim + _meta.linear_num_value_heads) * elem_size,
                _weights.linear_attn_conv_w[layer_idx]->data(),
                _weights.linear_attn_a_log[layer_idx]->data(),
                _weights.linear_attn_dt_bias[layer_idx]->data(),
                _meta.dtype,
                _weights.linear_attn_a_log[layer_idx]->dtype(),
                _weights.linear_attn_dt_bias[layer_idx]->dtype(),
                seqlen,
                _meta.linear_num_key_heads,
                _meta.linear_num_value_heads,
                _meta.linear_key_head_dim,
                _meta.linear_value_head_dim,
                _meta.linear_conv_kernel_dim,
                total_dim,
                1e-6f,
                q_scale);

            if (!_linear_recurrent_state[layer_idx]) {
                _linear_recurrent_state[layer_idx] = makeTensor(
                    {_meta.linear_num_value_heads, _meta.linear_key_head_dim, _meta.linear_value_head_dim},
                    WGINFER_DTYPE_F32);
            }
            tensor_t core_attn = scratch(
                _buf_scratch_a,
                {seqlen, _meta.linear_num_value_heads, _meta.linear_value_head_dim},
                _meta.dtype);
            ops::linear_attention(
                core_attn,
                q,
                k,
                v,
                g,
                beta,
                nullptr,
                _linear_recurrent_state[layer_idx]);

            tensor_t gated = scratch(
                _buf_scratch_b,
                {seqlen * _meta.linear_num_value_heads, _meta.linear_value_head_dim},
                _meta.dtype);
            wginfer::core::context().setDevice(_device_type, _device_id);
            ops::nvidia::gated_rms_norm(
                gated->data(),
                core_attn->data(),
                packed_ptr + qkv_dim * elem_size,
                _weights.linear_attn_norm_w[layer_idx]->data(),
                _meta.dtype,
                seqlen * _meta.linear_num_value_heads,
                _meta.linear_value_head_dim,
                _meta.epsilon,
                nullptr,
                _meta.linear_num_value_heads,
                total_dim);

            tensor_t gated_flat = gated->view({seqlen, value_dim});
            tensor_t attn_proj = scratch(_buf_scratch_d, {seqlen, _meta.hs}, _meta.dtype);
            ops::linear(attn_proj, gated_flat, _weights.linear_attn_o_w[layer_idx], nullptr);
            return attn_proj;
        }
        projected = projectLinearAttentionInputs(x_norm, seqlen, layer_idx);
    } else
#endif
    {
        projected = projectLinearAttentionInputs(x_norm, seqlen, layer_idx);
    }
    const size_t keep = (_meta.linear_conv_kernel_dim > 0) ? (_meta.linear_conv_kernel_dim - 1) : 0;
    if (keep > 0) {
        if (!_linear_qkv_history_gpu[layer_idx] ||
            _linear_qkv_history_gpu[layer_idx]->shape()[0] != keep ||
            _linear_qkv_history_gpu[layer_idx]->shape()[1] != qkv_dim) {
            _linear_qkv_history_gpu[layer_idx] = makeTensor({keep, qkv_dim}, _meta.dtype);
        }
#ifdef ENABLE_NVIDIA_API
        if (_device_type == WGINFER_DEVICE_NVIDIA) {
            nvidia::causal_conv1d_init_state(
                _linear_qkv_history_gpu[layer_idx]->data(),
                projected.qkv->data(),
                _meta.dtype,
                seqlen,
                qkv_dim,
                _meta.linear_conv_kernel_dim);
            _linear_qkv_history_rows[layer_idx] = keep;
        } else
#endif
        {
            const size_t elem_size = projected.qkv->elementSize();
            const size_t rows_to_keep = std::min(keep, seqlen);
            tensor_t history_slice = projected.qkv->slice(0, seqlen - rows_to_keep, seqlen);
            wginfer::core::context().setDevice(_device_type, _device_id);
            const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
            api->memcpy_sync(
                _linear_qkv_history_gpu[layer_idx]->data(),
                history_slice->data(),
                history_slice->numel() * elem_size,
                WGINFER_MEMCPY_H2H);
            _linear_qkv_history_rows[layer_idx] = rows_to_keep;
        }
    } else {
        _linear_qkv_history_rows[layer_idx] = 0;
    }

    tensor_t mixed_qkv = scratch(_buf_scratch_b, {seqlen, qkv_dim}, _meta.dtype);
    ops::causal_conv1d(mixed_qkv, projected.qkv, _weights.linear_attn_conv_w[layer_idx]);

    LinearPreparedTensors prepared = prepareLinearInputs(
        mixed_qkv,
        projected.z,
        projected.a,
        projected.b,
        seqlen,
        layer_idx);

    if (!_linear_recurrent_state[layer_idx]) {
        _linear_recurrent_state[layer_idx] = makeTensor(
            {_meta.linear_num_value_heads, _meta.linear_key_head_dim, _meta.linear_value_head_dim},
            WGINFER_DTYPE_F32);
    }
    tensor_t core_attn = scratch(
        _buf_scratch_a,
        {seqlen, _meta.linear_num_value_heads, _meta.linear_value_head_dim},
        _meta.dtype);
    ops::linear_attention(
        core_attn,
        prepared.q,
        prepared.k,
        prepared.v,
        prepared.g,
        prepared.beta,
        nullptr,
        _linear_recurrent_state[layer_idx]);

    tensor_t core_attn_2d =
        core_attn->view({seqlen * _meta.linear_num_value_heads, _meta.linear_value_head_dim});
    tensor_t gated = scratch(
        _buf_scratch_b,
        {seqlen * _meta.linear_num_value_heads, _meta.linear_value_head_dim},
        _meta.dtype);
    ops::gated_rms_norm(
        gated,
        core_attn_2d,
        prepared.z,
        _weights.linear_attn_norm_w[layer_idx],
        _meta.epsilon);

    tensor_t gated_flat = gated->view({seqlen, value_dim});
    tensor_t attn_proj = scratch(_buf_scratch_d, {seqlen, _meta.hs}, _meta.dtype);
    ops::linear(attn_proj, gated_flat, _weights.linear_attn_o_w[layer_idx], nullptr);
    return attn_proj;
}

tensor_t Model::decodeLinearAttentionLayer(tensor_t x_norm, size_t layer_idx) {
    const size_t key_dim = _meta.linear_num_key_heads * _meta.linear_key_head_dim;
    const size_t value_dim = _meta.linear_num_value_heads * _meta.linear_value_head_dim;
    const size_t qkv_dim = key_dim * 2 + value_dim;
#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA && _meta.linear_conv_kernel_dim >= 1) {
        const size_t total_dim = qkv_dim + value_dim + 2 * _meta.linear_num_value_heads;
        tensor_t z_view;
        const std::byte *qkv_ptr = nullptr;
        const std::byte *a_ptr = nullptr;
        const std::byte *b_ptr = nullptr;
        if (tensor_t packed_w = Tensor::joinRows({
                _weights.linear_attn_qkv_w[layer_idx],
                _weights.linear_attn_z_w[layer_idx],
                _weights.linear_attn_a_w[layer_idx],
                _weights.linear_attn_b_w[layer_idx]})) {
            tensor_t packed = scratch(_buf_scratch_a, {1, total_dim}, _meta.dtype);
            ops::linear(packed, x_norm, packed_w, nullptr);
            const size_t elem_size = packed->elementSize();
            qkv_ptr = packed->data();
            z_view = packed->view({total_dim})
                         ->slice(0, qkv_dim, qkv_dim + value_dim)
                         ->view({_meta.linear_num_value_heads, _meta.linear_value_head_dim});
            a_ptr = qkv_ptr + (qkv_dim + value_dim) * elem_size;
            b_ptr = a_ptr + _meta.linear_num_value_heads * elem_size;
        } else {
            LinearProjectedTensors projected = projectLinearAttentionInputs(x_norm, 1, layer_idx);
            qkv_ptr = projected.qkv->data();
            z_view = projected.z->view({_meta.linear_num_value_heads, _meta.linear_value_head_dim});
            a_ptr = projected.a->data();
            b_ptr = projected.b->data();
        }

        const size_t keep = _meta.linear_conv_kernel_dim - 1;
        std::byte *conv_state_ptr = nullptr;
        if (keep > 0) {
            ASSERT(_linear_qkv_history_gpu[layer_idx] != nullptr, "decodeLinearAttentionLayer: missing conv state");
            conv_state_ptr = _linear_qkv_history_gpu[layer_idx]->data();
        }
        tensor_t q = scratch(_buf_scratch_d, {1, _meta.linear_num_value_heads, _meta.linear_key_head_dim}, _meta.dtype);
        tensor_t k = scratch(_buf_scratch_e, {1, _meta.linear_num_value_heads, _meta.linear_key_head_dim}, _meta.dtype);
        tensor_t v = scratch(_buf_scratch_f, {1, _meta.linear_num_value_heads, _meta.linear_value_head_dim}, _meta.dtype);
        tensor_t g = scratch(_buf_lin_g, {1, _meta.linear_num_value_heads}, WGINFER_DTYPE_F32);
        tensor_t beta = scratch(_buf_lin_beta, {1, _meta.linear_num_value_heads}, WGINFER_DTYPE_F32);
        const float q_scale = _meta.linear_key_head_dim == 0
            ? 1.0f
            : std::pow(static_cast<float>(_meta.linear_key_head_dim), -0.5f);
        nvidia::linear_attn_decode_prep(
            q->data(),
            k->data(),
            v->data(),
            g->data(),
            beta->data(),
            conv_state_ptr,
            qkv_ptr,
            a_ptr,
            b_ptr,
            _weights.linear_attn_conv_w[layer_idx]->data(),
            _weights.linear_attn_a_log[layer_idx]->data(),
            _weights.linear_attn_dt_bias[layer_idx]->data(),
            _meta.dtype,
            _weights.linear_attn_a_log[layer_idx]->dtype(),
            _weights.linear_attn_dt_bias[layer_idx]->dtype(),
            _meta.linear_num_key_heads,
            _meta.linear_num_value_heads,
            _meta.linear_key_head_dim,
            _meta.linear_value_head_dim,
            _meta.linear_conv_kernel_dim,
            1e-6f,
            q_scale);

        ASSERT(_linear_recurrent_state[layer_idx] != nullptr, "decodeLinearAttentionLayer: missing recurrent state");
        // Keep _buf_scratch_a untouched while z_view aliases it in the packed path.
        tensor_t core_attn = scratch(
            _buf_scratch_b,
            {1, _meta.linear_num_value_heads, _meta.linear_value_head_dim},
            _meta.dtype);
        ops::linear_attention(
            core_attn,
            q,
            k,
            v,
            g,
            beta,
            _linear_recurrent_state[layer_idx],
            _linear_recurrent_state[layer_idx]);

        tensor_t core_attn_2d =
            core_attn->view({_meta.linear_num_value_heads, _meta.linear_value_head_dim});
        tensor_t gated = scratch(
            _buf_scratch_d,
            {_meta.linear_num_value_heads, _meta.linear_value_head_dim},
            _meta.dtype);
        ops::gated_rms_norm(
            gated,
            core_attn_2d,
            z_view,
            _weights.linear_attn_norm_w[layer_idx],
            _meta.epsilon);

        tensor_t gated_flat = gated->view({1, value_dim});
        tensor_t attn_proj = scratch(_buf_scratch_b, {1, _meta.hs}, _meta.dtype);
        ops::linear(attn_proj, gated_flat, _weights.linear_attn_o_w[layer_idx], nullptr);
        return attn_proj;
    }
#endif
    LinearProjectedTensors projected = projectLinearAttentionInputs(x_norm, 1, layer_idx);

    const size_t keep = (_meta.linear_conv_kernel_dim > 0) ? (_meta.linear_conv_kernel_dim - 1) : 0;
    tensor_t last_mixed_qkv;
    {
        const size_t elem_size = projected.qkv->elementSize();
        const size_t history_rows = _linear_qkv_history_rows[layer_idx];
        const size_t total_rows = history_rows + 1;
        tensor_t combined_qkv = makeTensor({total_rows, qkv_dim}, _meta.dtype);

        wginfer::core::context().setDevice(_device_type, _device_id);
        const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
        if (history_rows > 0 && _linear_qkv_history_gpu[layer_idx]) {
            api->memcpy_sync(
                combined_qkv->data(),
                _linear_qkv_history_gpu[layer_idx]->data(),
                history_rows * qkv_dim * elem_size,
                WGINFER_MEMCPY_H2H);
        }
        api->memcpy_sync(
            static_cast<std::byte *>(combined_qkv->data()) + history_rows * qkv_dim * elem_size,
            projected.qkv->data(),
            qkv_dim * elem_size,
            WGINFER_MEMCPY_H2H);

        tensor_t mixed_qkv = makeTensor({total_rows, qkv_dim}, _meta.dtype);
        ops::causal_conv1d(mixed_qkv, combined_qkv, _weights.linear_attn_conv_w[layer_idx]);
        last_mixed_qkv = mixed_qkv->slice(0, total_rows - 1, total_rows)->contiguous();

        if (keep > 0) {
            const size_t rows_to_keep = std::min(keep, total_rows);
            tensor_t src_slice = combined_qkv->slice(0, total_rows - rows_to_keep, total_rows);
            api->memcpy_sync(
                _linear_qkv_history_gpu[layer_idx]->data(),
                src_slice->data(),
                rows_to_keep * qkv_dim * elem_size,
                WGINFER_MEMCPY_H2H);
            _linear_qkv_history_rows[layer_idx] = rows_to_keep;
        } else {
            _linear_qkv_history_rows[layer_idx] = 0;
        }
    }

    LinearPreparedTensors prepared = prepareLinearInputs(
        last_mixed_qkv,
        projected.z,
        projected.a,
        projected.b,
        1,
        layer_idx);

    ASSERT(_linear_recurrent_state[layer_idx] != nullptr, "decodeLinearAttentionLayer: missing recurrent state");
    tensor_t core_attn = scratch(
        _buf_scratch_a,
        {1, _meta.linear_num_value_heads, _meta.linear_value_head_dim},
        _meta.dtype);
    ops::linear_attention(
        core_attn,
        prepared.q,
        prepared.k,
        prepared.v,
        prepared.g,
        prepared.beta,
        _linear_recurrent_state[layer_idx],
        _linear_recurrent_state[layer_idx]);

    tensor_t core_attn_2d =
        core_attn->view({_meta.linear_num_value_heads, _meta.linear_value_head_dim});
    tensor_t gated = scratch(
        _buf_scratch_b,
        {_meta.linear_num_value_heads, _meta.linear_value_head_dim},
        _meta.dtype);
    ops::gated_rms_norm(
        gated,
        core_attn_2d,
        prepared.z,
        _weights.linear_attn_norm_w[layer_idx],
        _meta.epsilon);

    tensor_t gated_flat = gated->view({1, value_dim});
    tensor_t attn_proj = scratch(_buf_scratch_d, {1, _meta.hs}, _meta.dtype);
    ops::linear(attn_proj, gated_flat, _weights.linear_attn_o_w[layer_idx], nullptr);
    return attn_proj;
}

tensor_t Model::prefillFullAttentionLayer(
    tensor_t x_norm,
    size_t layer_idx,
    size_t start_pos,
    const int64_t *mrope_pos_host,
    const int64_t *mrope_pos_dev) {
    const size_t seqlen = x_norm->shape()[0];
    const size_t rotary_dim = static_cast<size_t>(_meta.dh * _meta.partial_rotary_factor) & ~1ULL;

    tensor_t q, gate, k, v;
    ensureFullAttentionCacheCapacity(layer_idx, start_pos + seqlen, start_pos);

#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        const std::byte *q_ptr = nullptr;
        const std::byte *k_ptr = nullptr;
        const std::byte *v_ptr = nullptr;
        size_t packed_stride = 0;
        if (tensor_t qkv_w = Tensor::joinRows({
                _weights.full_attn_q_w[layer_idx],
                _weights.full_attn_k_w[layer_idx],
                _weights.full_attn_v_w[layer_idx]})) {
            const size_t q_dim = _meta.nh * _meta.dh * 2;
            const size_t kv_dim = _meta.nkvh * _meta.dh;
            packed_stride = q_dim + 2 * kv_dim;
            tensor_t qkv_proj = scratch(_buf_scratch_a, {seqlen, packed_stride}, _meta.dtype);
            ops::linear(qkv_proj, x_norm, qkv_w, nullptr);
            const size_t elem_size = qkv_proj->elementSize();
            q_ptr = qkv_proj->data();
            k_ptr = q_ptr + q_dim * elem_size;
            v_ptr = k_ptr + kv_dim * elem_size;
        } else {
            FullProjectedTensors projected = projectFullAttentionInputs(x_norm, seqlen, layer_idx);
            q_ptr = projected.q_proj->data();
            k_ptr = projected.k_proj->data();
            v_ptr = projected.v_proj->data();
        }
        q = scratch(_buf_scratch_d, {seqlen, _meta.nh, _meta.dh}, _meta.dtype);
        gate = scratch(_buf_scratch_c, {seqlen, _meta.nh * _meta.dh}, _meta.dtype);
        nvidia::full_attn_prep(
            q->data(),
            gate->data(),
            _full_k_cache[layer_idx]->data(),
            _full_v_cache[layer_idx]->data(),
            q_ptr,
            k_ptr,
            v_ptr,
            _weights.full_attn_q_norm_w[layer_idx]->data(),
            _weights.full_attn_k_norm_w[layer_idx]->data(),
            _meta.dtype,
            seqlen,
            _meta.nh,
            _meta.nkvh,
            _meta.dh,
            rotary_dim,
            start_pos,
            static_cast<int64_t>(start_pos),
            _meta.epsilon,
            _meta.theta,
            packed_stride,
            mrope_pos_dev,
            _meta.mrope_section_t,
            _meta.mrope_section_h,
            _meta.mrope_section_w,
            _meta.mrope_interleaved);
        k = _full_k_cache[layer_idx]->slice(0, 0, start_pos + seqlen);
        v = _full_v_cache[layer_idx]->slice(0, 0, start_pos + seqlen);
    } else
#endif
    {
        FullProjectedTensors projected = projectFullAttentionInputs(x_norm, seqlen, layer_idx);
        const std::vector<float> q_proj_host = tensorToHostF32(projected.q_proj);
        const size_t nh_dh = _meta.nh * _meta.dh;
        std::vector<float> q_host(seqlen * nh_dh), gate_host(seqlen * nh_dh);
        for (size_t seq = 0; seq < seqlen; ++seq) {
            for (size_t h = 0; h < _meta.nh; ++h) {
                const size_t src_off = (seq * _meta.nh + h) * _meta.dh * 2;
                const size_t dst_off = (seq * _meta.nh + h) * _meta.dh;
                std::copy_n(q_proj_host.data() + src_off, _meta.dh, q_host.data() + dst_off);
                std::copy_n(q_proj_host.data() + src_off + _meta.dh, _meta.dh, gate_host.data() + dst_off);
            }
        }
        tensor_t q_raw = hostF32ToTensor(q_host, {seqlen * _meta.nh, _meta.dh}, _meta.dtype);
        gate = hostF32ToTensor(gate_host, {seqlen, _meta.nh * _meta.dh}, _meta.dtype);

        tensor_t q_norm = makeTensor({seqlen * _meta.nh, _meta.dh}, _meta.dtype);
        ops::rms_norm(q_norm, q_raw, _weights.full_attn_q_norm_w[layer_idx], _meta.epsilon);
        tensor_t k_norm = makeTensor({seqlen * _meta.nkvh, _meta.dh}, _meta.dtype);
        ops::rms_norm(k_norm, projected.k_proj->view({seqlen * _meta.nkvh, _meta.dh}),
                      _weights.full_attn_k_norm_w[layer_idx], _meta.epsilon);
        v = projected.v_proj->view({seqlen, _meta.nkvh, _meta.dh});

        q = q_norm->view({seqlen, _meta.nh, _meta.dh});
        k = k_norm->view({seqlen, _meta.nkvh, _meta.dh});
        if (rotary_dim > 0) {
            tensor_t q_rope = makeTensor({seqlen, _meta.nh, _meta.dh}, _meta.dtype);
            tensor_t k_rope = makeTensor({seqlen, _meta.nkvh, _meta.dh}, _meta.dtype);
            if (mrope_pos_host != nullptr) {
                apply_mrope_partial_cpu(
                    q_rope, q, mrope_pos_host, seqlen, _meta.nh, _meta.dh, rotary_dim,
                    _meta.theta, _meta.mrope_section_t, _meta.mrope_section_h,
                    _meta.mrope_section_w, _meta.mrope_interleaved);
                apply_mrope_partial_cpu(
                    k_rope, k, mrope_pos_host, seqlen, _meta.nkvh, _meta.dh, rotary_dim,
                    _meta.theta, _meta.mrope_section_t, _meta.mrope_section_h,
                    _meta.mrope_section_w, _meta.mrope_interleaved);
            } else {
                tensor_t pos_ids = makeTensor({seqlen}, WGINFER_DTYPE_I64);
                std::vector<int64_t> host_pos(seqlen);
                for (size_t i = 0; i < seqlen; ++i) host_pos[i] = static_cast<int64_t>(start_pos + i);
                pos_ids->load(host_pos.data());
                ops::rope_partial(q_rope, q, pos_ids, _meta.theta, rotary_dim);
                ops::rope_partial(k_rope, k, pos_ids, _meta.theta, rotary_dim);
            }
            q = q_rope;
            k = k_rope;
        }
        appendToCache(_full_k_cache[layer_idx], k, start_pos);
        appendToCache(_full_v_cache[layer_idx], v, start_pos);
        k = _full_k_cache[layer_idx]->slice(0, 0, start_pos + seqlen);
        v = _full_v_cache[layer_idx]->slice(0, 0, start_pos + seqlen);
    }

    tensor_t attn_out = scratch(_buf_scratch_e, {seqlen, _meta.nh, _meta.dh}, _meta.dtype);
    ops::self_attention(attn_out, q, k, v, std::pow(static_cast<float>(_meta.dh), -0.5f));

    tensor_t attn_flat = attn_out->view({seqlen, _meta.nh * _meta.dh});
    tensor_t gated_attn = applyFullAttentionGate(attn_flat, gate, seqlen);

    tensor_t attn_proj = scratch(_buf_scratch_d, {seqlen, _meta.hs}, _meta.dtype);
    ops::linear(attn_proj, gated_attn, _weights.full_attn_o_w[layer_idx], nullptr);
    return attn_proj;
}

tensor_t Model::decodeFullAttentionLayer(
    tensor_t x_norm,
    size_t layer_idx,
    size_t start_pos,
    int64_t rope_pos) {
    const size_t rotary_dim = static_cast<size_t>(_meta.dh * _meta.partial_rotary_factor) & ~1ULL;

    tensor_t q, gate;
    ensureFullAttentionCacheCapacity(layer_idx, start_pos + 1, start_pos);

#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        const std::byte *q_ptr = nullptr;
        const std::byte *k_ptr = nullptr;
        const std::byte *v_ptr = nullptr;
        size_t packed_stride = 0;
        if (tensor_t qkv_w = Tensor::joinRows({
                _weights.full_attn_q_w[layer_idx],
                _weights.full_attn_k_w[layer_idx],
                _weights.full_attn_v_w[layer_idx]})) {
            const size_t q_dim = _meta.nh * _meta.dh * 2;
            const size_t kv_dim = _meta.nkvh * _meta.dh;
            packed_stride = q_dim + 2 * kv_dim;
            tensor_t qkv_proj = scratch(_buf_scratch_a, {1, packed_stride}, _meta.dtype);
            ops::linear(qkv_proj, x_norm, qkv_w, nullptr);
            const size_t elem_size = qkv_proj->elementSize();
            q_ptr = qkv_proj->data();
            k_ptr = q_ptr + q_dim * elem_size;
            v_ptr = k_ptr + kv_dim * elem_size;
        } else {
            FullProjectedTensors projected = projectFullAttentionInputs(x_norm, 1, layer_idx);
            q_ptr = projected.q_proj->data();
            k_ptr = projected.k_proj->data();
            v_ptr = projected.v_proj->data();
        }
        q = scratch(_buf_scratch_d, {1, _meta.nh, _meta.dh}, _meta.dtype);
        gate = scratch(_buf_scratch_c, {1, _meta.nh * _meta.dh}, _meta.dtype);
        nvidia::full_attn_prep(
            q->data(),
            gate->data(),
            _full_k_cache[layer_idx]->data(),
            _full_v_cache[layer_idx]->data(),
            q_ptr,
            k_ptr,
            v_ptr,
            _weights.full_attn_q_norm_w[layer_idx]->data(),
            _weights.full_attn_k_norm_w[layer_idx]->data(),
            _meta.dtype,
            1,
            _meta.nh,
            _meta.nkvh,
            _meta.dh,
            rotary_dim,
            start_pos,
            rope_pos,
            _meta.epsilon,
            _meta.theta,
            packed_stride);
    } else
#endif
    {
        FullProjectedTensors projected = projectFullAttentionInputs(x_norm, 1, layer_idx);
        const std::vector<float> q_proj_host = tensorToHostF32(projected.q_proj);
        const size_t nh_dh = _meta.nh * _meta.dh;
        std::vector<float> q_host(nh_dh), gate_host(nh_dh);
        for (size_t h = 0; h < _meta.nh; ++h) {
            std::copy_n(q_proj_host.data() + h * _meta.dh * 2, _meta.dh, q_host.data() + h * _meta.dh);
            std::copy_n(q_proj_host.data() + h * _meta.dh * 2 + _meta.dh, _meta.dh, gate_host.data() + h * _meta.dh);
        }
        tensor_t q_raw = hostF32ToTensor(q_host, {_meta.nh, _meta.dh}, _meta.dtype);
        gate = hostF32ToTensor(gate_host, {1, _meta.nh * _meta.dh}, _meta.dtype);

        tensor_t q_norm = makeTensor({_meta.nh, _meta.dh}, _meta.dtype);
        ops::rms_norm(q_norm, q_raw, _weights.full_attn_q_norm_w[layer_idx], _meta.epsilon);
        q = q_norm->view({1, _meta.nh, _meta.dh});

        tensor_t k_norm = makeTensor({_meta.nkvh, _meta.dh}, _meta.dtype);
        ops::rms_norm(k_norm, projected.k_proj->view({_meta.nkvh, _meta.dh}),
                      _weights.full_attn_k_norm_w[layer_idx], _meta.epsilon);
        tensor_t k = k_norm->view({1, _meta.nkvh, _meta.dh});
        tensor_t v = projected.v_proj->view({1, _meta.nkvh, _meta.dh});

        if (rotary_dim > 0) {
            tensor_t pos_ids = makeTensor({1}, WGINFER_DTYPE_I64);
            pos_ids->load(&rope_pos);
            tensor_t q_rope = makeTensor({1, _meta.nh, _meta.dh}, _meta.dtype);
            tensor_t k_rope = makeTensor({1, _meta.nkvh, _meta.dh}, _meta.dtype);
            ops::rope_partial(q_rope, q, pos_ids, _meta.theta, rotary_dim);
            ops::rope_partial(k_rope, k, pos_ids, _meta.theta, rotary_dim);
            q = q_rope;
            k = k_rope;
        }
        appendToCache(_full_k_cache[layer_idx], k, start_pos);
        appendToCache(_full_v_cache[layer_idx], v, start_pos);
    }

    tensor_t k_ready = _full_k_cache[layer_idx]->slice(0, 0, start_pos + 1);
    tensor_t v_ready = _full_v_cache[layer_idx]->slice(0, 0, start_pos + 1);
    tensor_t attn_out = scratch(_buf_scratch_e, {1, _meta.nh, _meta.dh}, _meta.dtype);
    ops::self_attention(attn_out, q, k_ready, v_ready, std::pow(static_cast<float>(_meta.dh), -0.5f));

    tensor_t attn_flat = attn_out->view({1, _meta.nh * _meta.dh});
    tensor_t gated_attn = applyFullAttentionGate(attn_flat, gate, 1);

    tensor_t attn_proj = scratch(_buf_scratch_d, {1, _meta.hs}, _meta.dtype);
    ops::linear(attn_proj, gated_attn, _weights.full_attn_o_w[layer_idx], nullptr);
    return attn_proj;
}

tensor_t Model::finalLogitsFromHidden(tensor_t x_norm, size_t seqlen, size_t output_rows) const {
    tensor_t norm_rows = output_rows < seqlen ? x_norm->slice(0, 0, output_rows) : x_norm;
    tensor_t logits = scratch(_buf_logits, {output_rows, _meta.voc}, _meta.dtype);
    tensor_t out_embed = _weights.out_embed ? _weights.out_embed : _weights.in_embed;
    ops::linear(logits, norm_rows, out_embed, nullptr);
    return logits;
}

tensor_t Model::applyFullAttentionGate(tensor_t attn_flat, tensor_t gate, size_t seqlen) const {
    tensor_t gated = scratch(_buf_scratch_f, {seqlen, _meta.nh * _meta.dh}, _meta.dtype);
    ops::mul_sigmoid(gated, attn_flat, gate);
    return gated;
}

void Model::runMLPBlock(tensor_t x, tensor_t x_norm, size_t layer_idx, size_t output_rows) const {
    const size_t seqlen = x->shape()[0];
    tensor_t hidden;
    if (tensor_t gate_up_w = Tensor::joinRows({_weights.mlp_gate_w[layer_idx], _weights.mlp_up_w[layer_idx]})) {
        tensor_t gate_up = scratch(_buf_scratch_a, {seqlen, 2 * _meta.di}, _meta.dtype);
        ops::linear(gate_up, x_norm, gate_up_w, nullptr);
        hidden = scratch(_buf_scratch_b, {seqlen, _meta.di}, _meta.dtype);
        ops::swiglu_packed(hidden, gate_up);
    } else {
        tensor_t gate_proj = scratch(_buf_scratch_a, {seqlen, _meta.di}, _meta.dtype);
        tensor_t up_proj = scratch(_buf_scratch_b, {seqlen, _meta.di}, _meta.dtype);
        ops::linear(gate_proj, x_norm, _weights.mlp_gate_w[layer_idx], nullptr);
        ops::linear(up_proj, x_norm, _weights.mlp_up_w[layer_idx], nullptr);
        ops::swiglu(gate_proj, gate_proj, up_proj);
        hidden = gate_proj;
    }
    tensor_t mlp_out = scratch(_buf_scratch_c, {seqlen, _meta.hs}, _meta.dtype);
    ops::linear(mlp_out, hidden, _weights.mlp_down_w[layer_idx], nullptr);

    if (layer_idx + 1 < _meta.nlayer) {
        ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.attn_norm_w[layer_idx + 1], _meta.epsilon);
    } else if (output_rows == seqlen) {
        ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.out_norm_w, _meta.epsilon);
    } else {
        const size_t tail_start = seqlen - output_rows;
        ops::fused_add_rms_norm(
            x_norm->slice(0, 0, output_rows),
            x->slice(0, tail_start, seqlen),
            mlp_out->slice(0, tail_start, seqlen),
            _weights.out_norm_w,
            _meta.epsilon);
    }
}

tensor_t Model::prefillLogitsFromHidden(
    tensor_t x,
    size_t ntoken,
    size_t output_rows,
    const int64_t *mrope_pos_host,
    size_t mrope_pos_len) {
    CHECK_ARGUMENT(
        mrope_pos_host != nullptr || mrope_pos_len == 0,
        "Qwen3.5 3D position_ids pointer must not be null when length is non-zero");
    const int64_t *mrope_pos_dev = nullptr;
    if (mrope_pos_host != nullptr) {
        CHECK_ARGUMENT(mrope_pos_len == 3 * ntoken, "Qwen3.5 3D position_ids must have length 3 * seqlen");
#ifdef ENABLE_NVIDIA_API
        if (_device_type == WGINFER_DEVICE_NVIDIA) {
            wginfer::core::context().setDevice(_device_type, _device_id);
            tensor_t mrope_pos = scratch(_buf_mrope_pos, {3, ntoken}, WGINFER_DTYPE_I64);
            mrope_pos->load(mrope_pos_host);
            mrope_pos_dev = reinterpret_cast<const int64_t *>(mrope_pos->data());
        }
#endif
    }
    tensor_t x_norm = scratch(_buf_x_norm, {ntoken, _meta.hs}, _meta.dtype);
    if (_meta.nlayer > 0) {
        ops::rms_norm(x_norm, x, _weights.attn_norm_w[0], _meta.epsilon);
        for (size_t i = 0; i < _meta.nlayer; ++i) {
            prefillDecoderLayer(x, x_norm, i, 0, output_rows, mrope_pos_host, mrope_pos_dev);
        }
    } else {
        auto hidden = output_rows < ntoken ? x->slice(0, ntoken - output_rows, ntoken) : x;
        auto out_norm_dst = output_rows < ntoken ? x_norm->slice(0, 0, output_rows) : x_norm;
        ops::rms_norm(out_norm_dst, hidden, _weights.out_norm_w, _meta.epsilon);
    }
    return finalLogitsFromHidden(x_norm, ntoken, output_rows);
}

tensor_t Model::prefillLogits(const int64_t *token_ids, size_t ntoken, size_t output_rows) {
    _graph_needs_sync_from_default = true;
    tensor_t input_ids = scratch(_buf_input_ids, {ntoken}, WGINFER_DTYPE_I64);
    input_ids->load(token_ids);
    tensor_t x = scratch(_buf_x, {ntoken, _meta.hs}, _meta.dtype);
    ops::embedding(x, input_ids, _weights.in_embed);
    return prefillLogitsFromHidden(x, ntoken, output_rows, nullptr, 0);
}

tensor_t Model::prefillLogitsEmbeds(
    tensor_t inputs_embeds,
    size_t output_rows,
    const int64_t *position_ids_3d,
    size_t position_ids_len) {
    CHECK_ARGUMENT(inputs_embeds != nullptr, "Qwen3.5 inputs_embeds must not be null");
    CHECK_ARGUMENT(inputs_embeds->ndim() == 2, "Qwen3.5 inputs_embeds must be a 2D tensor [seqlen, hidden_size]");
    const size_t ntoken = inputs_embeds->shape()[0];
    CHECK_ARGUMENT(ntoken > 0, "Qwen3.5 inputs_embeds seqlen must be positive");
    CHECK_ARGUMENT(inputs_embeds->shape()[1] == _meta.hs, "Qwen3.5 inputs_embeds hidden_size mismatch");
    CHECK_ARGUMENT(inputs_embeds->dtype() == _meta.dtype, "Qwen3.5 inputs_embeds dtype mismatch");
    CHECK_ARGUMENT(
        inputs_embeds->deviceType() == _device_type && inputs_embeds->deviceId() == _device_id,
        "Qwen3.5 inputs_embeds device mismatch");
    CHECK_ARGUMENT(inputs_embeds->isContiguous(), "Qwen3.5 inputs_embeds must be contiguous");

    _graph_needs_sync_from_default = true;
    tensor_t x = scratch(_buf_x, {ntoken, _meta.hs}, _meta.dtype);
    wginfer::core::context().setDevice(_device_type, _device_id);
    const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
    api->memcpy_sync(
        x->data(),
        inputs_embeds->data(),
        inputs_embeds->numel() * inputs_embeds->elementSize(),
        (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2D);
    return prefillLogitsFromHidden(x, ntoken, output_rows, position_ids_3d, position_ids_len);
}

void Model::prefillDecoderLayer(
    tensor_t x,
    tensor_t x_norm,
    size_t layer_idx,
    size_t start_pos,
    size_t output_rows,
    const int64_t *mrope_pos_host,
    const int64_t *mrope_pos_dev) {
    tensor_t attn_proj;
    if (_layer_types[layer_idx] == LayerType::LinearAttention) {
        attn_proj = prefillLinearAttentionLayer(x_norm, layer_idx);
    } else {
        attn_proj = prefillFullAttentionLayer(x_norm, layer_idx, start_pos, mrope_pos_host, mrope_pos_dev);
    }
    ops::fused_add_rms_norm(x_norm, x, attn_proj, _weights.mlp_norm_w[layer_idx], _meta.epsilon);
    runMLPBlock(x, x_norm, layer_idx, output_rows);
}

tensor_t Model::decodeOneTokenLogits(int64_t token_id) {
    const int64_t rope_pos = static_cast<int64_t>(_cache_len) + _rope_delta;
    CHECK_ARGUMENT(rope_pos >= 0, "Qwen3.5 decodeOneTokenLogits: negative rope position");
    _graph_needs_sync_from_default = true;
    tensor_t input_ids = scratch(_buf_input_ids, {1}, WGINFER_DTYPE_I64);
    input_ids->load(&token_id);
    tensor_t x = scratch(_buf_x, {1, _meta.hs}, _meta.dtype);
    ops::embedding(x, input_ids, _weights.in_embed);
    tensor_t x_norm = scratch(_buf_x_norm, {1, _meta.hs}, _meta.dtype);
    if (_meta.nlayer > 0) {
        ops::rms_norm(x_norm, x, _weights.attn_norm_w[0], _meta.epsilon);
        for (size_t i = 0; i < _meta.nlayer; ++i) {
            decodeDecoderLayer(x, x_norm, i, _cache_len, rope_pos);
        }
    } else {
        ops::rms_norm(x_norm, x, _weights.out_norm_w, _meta.epsilon);
    }
    return finalLogitsFromHidden(x_norm, 1, 1);
}

void Model::decodeDecoderLayer(
    tensor_t x,
    tensor_t x_norm,
    size_t layer_idx,
    size_t start_pos,
    int64_t rope_pos) {
    tensor_t attn_proj;
    if (_layer_types[layer_idx] == LayerType::LinearAttention) {
        attn_proj = decodeLinearAttentionLayer(x_norm, layer_idx);
    } else {
        attn_proj = decodeFullAttentionLayer(x_norm, layer_idx, start_pos, rope_pos);
    }
    ops::fused_add_rms_norm(x_norm, x, attn_proj, _weights.mlp_norm_w[layer_idx], _meta.epsilon);
    runMLPBlock(x, x_norm, layer_idx, 1);
}

int64_t Model::greedyNextToken(tensor_t logits) const {
    tensor_t last_logits = logits->slice(0, logits->shape()[0] - 1, logits->shape()[0])->view({_meta.voc});
    tensor_t max_idx = scratch(_buf_max_idx, {1}, WGINFER_DTYPE_I64);
    tensor_t max_val = scratch(_buf_max_val, {1}, _meta.dtype);
#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        wginfer::core::context().setDevice(_device_type, _device_id);
        tensor_t ws = scratch(
            _buf_argmax_ws,
            {std::max<size_t>(1, ops::nvidia::argmax_workspace_bytes(_meta.voc))},
            WGINFER_DTYPE_BYTE);
        ops::nvidia::argmax(
            reinterpret_cast<int64_t *>(max_idx->data()),
            max_val->data(),
            last_logits->data(),
            last_logits->dtype(),
            last_logits->numel(),
            nullptr,
            ws->data());
    } else
#endif
    {
        ops::argmax(max_idx, max_val, last_logits);
    }

    int64_t host_result = 0;
    wginfer::core::context().setDevice(_device_type, _device_id);
    const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
    api->memcpy_sync(
        &host_result,
        max_idx->data(),
        sizeof(int64_t),
        (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2H);
    return host_result;
}

int64_t Model::infer(
    const int64_t *token_ids,
    size_t ntoken,
    int top_k,
    float top_p,
    float temperature) {
    CHECK_ARGUMENT(token_ids != nullptr, "Qwen3.5 infer: token_ids must not be null");
    CHECK_ARGUMENT(ntoken > 0, "Qwen3.5 infer: ntoken must be positive");
    wginfer::core::context().setDevice(_device_type, _device_id);

    const bool greedy = (top_k == 1) || (temperature <= 0.0f);
    if (greedy && _cache_len > 0 && ntoken == 1 && _decode_graph != nullptr) {
        const int64_t rope_pos = static_cast<int64_t>(_cache_len) + _rope_delta;
        CHECK_ARGUMENT(rope_pos >= 0, "Qwen3.5 infer: negative rope position");
        for (size_t i = 0; i < _meta.nlayer; ++i) {
            if (_layer_types[i] == LayerType::FullAttention) {
                ensureFullAttentionCacheCapacity(i, _cache_len + 1, _cache_len);
            }
        }
        if (auto next = _decode_graph->try_infer_greedy(
                _meta,
                _layer_types,
                _weights,
                _full_k_cache,
                _full_v_cache,
                _linear_recurrent_state,
                _linear_qkv_history_gpu,
                token_ids[0],
                _cache_len,
                rope_pos,
                _graph_needs_sync_from_default)) {
            _cache_len += 1;
            return *next;
        }
    }

    tensor_t logits;
    if (_cache_len == 0) {
        _rope_delta = 0;
        logits = prefillLogits(token_ids, ntoken, 1);
        _cache_len = ntoken;
    } else if (ntoken == 1) {
        logits = decodeOneTokenLogits(token_ids[0]);
        _cache_len += 1;
    } else {
        for (size_t i = 0; i < ntoken; ++i) {
            logits = decodeOneTokenLogits(token_ids[i]);
            _cache_len += 1;
        }
    }

    if (greedy) {
        return greedyNextToken(logits);
    }

    tensor_t last_logits = logits->slice(0, logits->shape()[0] - 1, logits->shape()[0])->view({_meta.voc});
    return models::sample_from_logits(tensorToHostF32(last_logits), top_k, top_p, temperature);
}

int64_t Model::inferEmbeds(
    tensor_t inputs_embeds,
    const int64_t *position_ids_3d,
    size_t position_ids_len,
    int64_t rope_delta,
    int top_k,
    float top_p,
    float temperature) {
    CHECK_ARGUMENT(_cache_len == 0, "Qwen3.5 inferEmbeds: cache must be empty (call reset_cache first)");
    wginfer::core::context().setDevice(_device_type, _device_id);

    tensor_t logits = prefillLogitsEmbeds(inputs_embeds, 1, position_ids_3d, position_ids_len);
    _cache_len = inputs_embeds->shape()[0];
    _rope_delta = rope_delta;

    const bool greedy = (top_k == 1) || (temperature <= 0.0f);
    if (greedy) {
        return greedyNextToken(logits);
    }

    tensor_t last_logits = logits->slice(0, logits->shape()[0] - 1, logits->shape()[0])->view({_meta.voc});
    return models::sample_from_logits(tensorToHostF32(last_logits), top_k, top_p, temperature);
}

tensor_t Model::buildMultimodalEmbeds(
    const int64_t *token_ids,
    size_t ntoken,
    tensor_t image_embeds,
    int64_t image_token_id,
    tensor_t video_embeds,
    int64_t video_token_id) const {
    CHECK_ARGUMENT(token_ids != nullptr, "Qwen3.5 buildMultimodalEmbeds: token_ids must not be null");
    CHECK_ARGUMENT(ntoken > 0, "Qwen3.5 buildMultimodalEmbeds: ntoken must be positive");
    CHECK_ARGUMENT(
        image_token_id < 0 || video_token_id < 0 || image_token_id != video_token_id,
        "Qwen3.5 buildMultimodalEmbeds: image_token_id and video_token_id must be distinct");
    ASSERT(_weights.in_embed != nullptr, "Qwen3.5 buildMultimodalEmbeds: missing in_embed weight");

    auto validate_mm = [&](const tensor_t &t, const char *name) {
        if (!t) {
            return;
        }
        CHECK_ARGUMENT(t->ndim() == 2, std::string(name) + " must be a 2D tensor");
        CHECK_ARGUMENT(t->shape()[1] == _meta.hs, std::string(name) + " hidden_size mismatch");
        CHECK_ARGUMENT(t->dtype() == _meta.dtype, std::string(name) + " dtype mismatch");
        CHECK_ARGUMENT(
            t->deviceType() == _device_type && t->deviceId() == _device_id,
            std::string(name) + " device mismatch");
        CHECK_ARGUMENT(t->isContiguous(), std::string(name) + " must be contiguous");
    };
    validate_mm(image_embeds, "image_embeds");
    validate_mm(video_embeds, "video_embeds");

    std::vector<int64_t> safe_tokens(token_ids, token_ids + ntoken);
    std::vector<int64_t> image_positions;
    std::vector<int64_t> video_positions;
    for (size_t i = 0; i < ntoken; ++i) {
        if (image_token_id >= 0 && safe_tokens[i] == image_token_id) {
            image_positions.push_back(static_cast<int64_t>(i));
            safe_tokens[i] = 0;
        } else if (video_token_id >= 0 && safe_tokens[i] == video_token_id) {
            video_positions.push_back(static_cast<int64_t>(i));
            safe_tokens[i] = 0;
        }
    }

    const size_t img_rows = image_embeds ? image_embeds->shape()[0] : 0;
    const size_t vid_rows = video_embeds ? video_embeds->shape()[0] : 0;
    CHECK_ARGUMENT(
        image_positions.size() == img_rows,
        "Qwen3.5 buildMultimodalEmbeds: image placeholder token count does not match image_embeds rows");
    CHECK_ARGUMENT(
        video_positions.size() == vid_rows,
        "Qwen3.5 buildMultimodalEmbeds: video placeholder token count does not match video_embeds rows");

    wginfer::core::context().setDevice(_device_type, _device_id);
    tensor_t ids_dev = makeTensor({ntoken}, WGINFER_DTYPE_I64);
    ids_dev->load(safe_tokens.data());
    tensor_t out = makeTensor({ntoken, _meta.hs}, _meta.dtype);
    ops::embedding(out, ids_dev, _weights.in_embed);

    const size_t row_bytes = _meta.hs * out->elementSize();
    auto scatter = [&](const tensor_t &mm, const std::vector<int64_t> &positions) {
        if (!mm || positions.empty()) {
            return;
        }
#ifdef ENABLE_NVIDIA_API
        if (_device_type == WGINFER_DEVICE_NVIDIA) {
            tensor_t idx_dev = makeTensor({positions.size()}, WGINFER_DTYPE_I64);
            idx_dev->load(positions.data());
            nvidia::scatter_rows(
                out->data(),
                mm->data(),
                reinterpret_cast<const int64_t *>(idx_dev->data()),
                positions.size(),
                row_bytes);
            return;
        }
#endif
        for (size_t k = 0; k < positions.size(); ++k) {
            std::memcpy(
                out->data() + static_cast<size_t>(positions[k]) * row_bytes,
                mm->data() + k * row_bytes,
                row_bytes);
        }
    };

    scatter(image_embeds, image_positions);
    scatter(video_embeds, video_positions);
    return out;
}

} // namespace wginfer::models::qwen3_5
