#include "model.hpp"
#include "../common/sampling.hpp"
#include "../../core/wginfer_core.hpp"
#include "../../device/runtime_api.hpp"
#include "../../ops/rearrange/op.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace wginfer::models::qwen2 {

namespace {

std::atomic<uint64_t> g_next_request_id{1};

std::shared_ptr<KVPagePool> make_pool(const ModelMeta &m, wginferDeviceType_t device, int device_id,
                                      std::optional<size_t> page_size, size_t pages) {
    const size_t size = page_size.value_or(device == WGINFER_DEVICE_METAX ? 0 : 16);
    if (size == 0) {
        CHECK_ARGUMENT(pages == 0, "kv_pool_pages requires a positive kv_page_size");
        return nullptr;
    }
    if (pages == 0) pages = m.maxseq / size + (m.maxseq % size != 0);
    return std::make_shared<KVPagePool>(KVCacheSpec{m.nlayer, m.nkvh, m.dh, m.dh, m.dtype, device, device_id},
                                        size, pages);
}

tensor_t token_rows(const tensor_t &tensor, const KVWriteRun &run) {
    return run.count == tensor->shape()[0] ? tensor : tensor->slice(0, run.input_row, run.input_row + run.count);
}

tensor_t optional_bias(const tensor_t &bias) {
    // Qwen2 accepts both a missing weight and a zero-element tensor for an omitted bias.
    return bias && bias->numel() == 0 ? nullptr : bias;
}

} // namespace

void Model::setWeight(const std::string &name, tensor_t tensor) {
    std::lock_guard<std::mutex> lock(_execution);
    if (!tensor) {
        throw std::invalid_argument("tensor must not be null");
    }
    _graph_needs_sync_from_default = true;
    if (_decode_graph) {
        _decode_graph->invalidate();
    }
    if (name == "in_embed") {
        _weights.in_embed = std::move(tensor);
        return;
    }
    if (name == "out_embed") {
        _weights.out_embed = std::move(tensor);
        return;
    }
    if (name == "out_norm_w") {
        _weights.out_norm_w = std::move(tensor);
        return;
    }
    throw std::invalid_argument("Unknown global Qwen2 weight: " + name);
}

void Model::setLayerWeight(const std::string &name, size_t layer_idx, tensor_t tensor) {
    std::lock_guard<std::mutex> lock(_execution);
    if (!tensor) {
        throw std::invalid_argument("tensor must not be null");
    }
    if (layer_idx >= _meta.nlayer) {
        throw std::out_of_range("Qwen2 layer_idx out of range");
    }
    _graph_needs_sync_from_default = true;
    if (_decode_graph) {
        _decode_graph->invalidate();
    }
    if (name == "attn_norm_w") {
        _weights.attn_norm_w.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_q_w") {
        _weights.attn_q_w.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_q_b") {
        _weights.attn_q_b.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_k_w") {
        _weights.attn_k_w.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_k_b") {
        _weights.attn_k_b.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_v_w") {
        _weights.attn_v_w.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_v_b") {
        _weights.attn_v_b.at(layer_idx) = std::move(tensor);
    } else if (name == "attn_o_w") {
        _weights.attn_o_w.at(layer_idx) = std::move(tensor);
    } else if (name == "mlp_norm_w") {
        _weights.mlp_norm_w.at(layer_idx) = std::move(tensor);
    } else if (name == "mlp_gate_w") {
        _weights.mlp_gate_w.at(layer_idx) = std::move(tensor);
    } else if (name == "mlp_up_w") {
        _weights.mlp_up_w.at(layer_idx) = std::move(tensor);
    } else if (name == "mlp_down_w") {
        _weights.mlp_down_w.at(layer_idx) = std::move(tensor);
    } else {
        throw std::invalid_argument("Unknown per-layer Qwen2 weight: " + name);
    }
}

Model::Model(const ModelMeta &meta, wginferDeviceType_t device_type, int device_id,
             std::optional<size_t> page_size, size_t pool_pages)
    : _meta(meta), _device_type(device_type), _device_id(device_id),
      _pool(make_pool(meta, device_type, device_id, page_size, pool_pages)),
#ifdef ENABLE_NVIDIA_API
      _decode_graph((device_type == WGINFER_DEVICE_NVIDIA && _pool) ? create_nvidia_decode_graph(device_id) : nullptr),
#endif
      _default_request(*this) {
    // 初始化权重数组
    _weights.attn_norm_w.resize(_meta.nlayer);
    _weights.attn_q_w.resize(_meta.nlayer);
    _weights.attn_q_b.resize(_meta.nlayer);
    _weights.attn_k_w.resize(_meta.nlayer);
    _weights.attn_k_b.resize(_meta.nlayer);
    _weights.attn_v_w.resize(_meta.nlayer);
    _weights.attn_v_b.resize(_meta.nlayer);
    _weights.attn_o_w.resize(_meta.nlayer);
    _weights.mlp_norm_w.resize(_meta.nlayer);
    _weights.mlp_gate_w.resize(_meta.nlayer);
    _weights.mlp_up_w.resize(_meta.nlayer);
    _weights.mlp_down_w.resize(_meta.nlayer);
}

Model::~Model() {
    _decode_graph.reset();
    // 智能指针会自动管理内存
}

Request::Request(Model &model)
    : _model(model), _id(g_next_request_id.fetch_add(1, std::memory_order_relaxed)) {
    if (model._pool) {
        _pages = std::make_unique<KVPageTable>(model._pool);
        return;
    }
    const auto &m = model.meta();
    for (size_t i = 0; i < m.nlayer; ++i) {
        _keys.push_back(Tensor::create({m.maxseq, m.nkvh, m.dh}, m.dtype, model._device_type, model._device_id));
        _values.push_back(Tensor::create({m.maxseq, m.nkvh, m.dh}, m.dtype, model._device_type, model._device_id));
    }
}

std::unique_ptr<Request> Model::create_request() {
    return std::unique_ptr<Request>(new Request(*this));
}

void Request::check_append(size_t count) const {
    CHECK_ARGUMENT(count > 0, "infer requires at least one input token");
    CHECK_ARGUMENT(count <= _model.meta().maxseq - _length, "request exceeds the model context length");
}

void Request::reset_cache() {
    std::lock_guard<std::mutex> lock(_model._execution);
    if (_pages) _pages->reset();
    _length = 0;
    ++_epoch;
}

KVCacheStats Request::kv_cache_stats() const {
    std::lock_guard<std::mutex> lock(_model._execution);
    if (_pages) return {_length, _pages->pool().reservedBytes()};
    size_t bytes = 0;
    for (size_t i = 0; i < _keys.size(); ++i) {
        bytes += (_keys[i]->numel() + _values[i]->numel()) * _keys[i]->elementSize();
    }
    return {_length, bytes};
}

std::vector<int32_t> Request::page_ids() const {
    std::lock_guard<std::mutex> lock(_model._execution);
    return _pages ? _pages->ids() : std::vector<int32_t>{};
}

int64_t Request::infer(const int64_t *ids, size_t count, int top_k, float top_p, float temperature) {
    std::lock_guard<std::mutex> lock(_model._execution);
    check_append(count);
    KVPageTable::Reservation appended(_pages.get(), _length + count);
    const int64_t token = _model.infer(*this, ids, count, top_k, top_p, temperature);
    appended.commit();
    _length += count;
    return token;
}

void Model::reset_cache() { _default_request.reset_cache(); }
KVCacheStats Model::kv_cache_stats() const { return _default_request.kv_cache_stats(); }

tensor_t Model::activation(TensorBuffer &buffer, const std::vector<size_t> &shape) {
    return buffer.get(shape, _meta.dtype, _device_type, _device_id);
}

// 有就复用，没有就创建
void Model::ensure_tensor(tensor_t &tensor, const std::vector<size_t> &shape, wginferDataType_t dtype) {
    const bool need_new = (!tensor)
                       || tensor->dtype() != dtype
                       || tensor->deviceType() != _device_type
                       || tensor->deviceId() != _device_id
                       || tensor->shape() != shape;
    if (need_new) {
        tensor = Tensor::create(shape, dtype, _device_type, _device_id);
    }
}

// transformer block
void Model::forward_transformer_block(Request &request, size_t layer_idx, const tensor_t &x, const tensor_t &x_norm,
                                      size_t seqlen, size_t total_len, size_t output_rows, tensor_t pos_ids_q,
                                      const std::vector<KVWriteRun> &writes) {
    // 设置设备上下文
    wginfer::core::context().setDevice(_device_type, _device_id);

    const size_t q_width = _meta.nh * _meta.dh, kv_width = _meta.nkvh * _meta.dh;
    const auto &qw = _weights.attn_q_w[layer_idx], &kw = _weights.attn_k_w[layer_idx], &vw = _weights.attn_v_w[layer_idx];
    const auto qb = optional_bias(_weights.attn_q_b[layer_idx]);
    const auto kb = optional_bias(_weights.attn_k_b[layer_idx]);
    const auto vb = optional_bias(_weights.attn_v_b[layer_idx]);
    auto q_rope = activation(_q_rope, {seqlen, _meta.nh, _meta.dh});
    const auto &keys = _pool ? _pool->keys(layer_idx) : request._keys[layer_idx];
    const auto &values = _pool ? _pool->values(layer_idx) : request._values[layer_idx];
    auto weights = _device_type == WGINFER_DEVICE_NVIDIA ? Tensor::joinRows({qw, kw, vw}) : nullptr;
    auto bias = weights ? Tensor::joinRows({qb, kb, vb}) : nullptr;
    tensor_t packed, projected_k;
    if (weights && (bias || (!qb && !kb && !vb))) {
        packed = activation(_qkv, {seqlen, _meta.nh + 2 * _meta.nkvh, _meta.dh});
        ops::linear(packed->view({seqlen, q_width + 2 * kv_width}), x_norm, weights, bias);
    } else {
        auto q = activation(_q_flat, {seqlen, q_width});
        auto k = activation(_k_flat, {seqlen, kv_width});
        ops::linear(q, x_norm, qw, qb);
        ops::linear(k, x_norm, kw, kb);
        ops::rope(q_rope, q->view(q_rope->shape()), pos_ids_q, _meta.theta);
        projected_k = k->view({seqlen, _meta.nkvh, _meta.dh});
    }
    for (const auto &run : writes) {
        const size_t end = run.physical_row + run.count;
        auto key = keys->slice(0, run.physical_row, end);
        auto value = values->slice(0, run.physical_row, end);
        auto positions = token_rows(pos_ids_q, run);
        if (packed) {
            ops::split_qkv_rope(token_rows(q_rope, run), key, value, token_rows(packed, run), positions, _meta.theta);
        } else {
            ops::linear(value->view({run.count, kv_width}), token_rows(x_norm, run), vw, vb);
            ops::rope(key, token_rows(projected_k, run), positions, _meta.theta);
        }
    }

    auto attn_out = activation(_attn_out, {seqlen, _meta.nh, _meta.dh});
    const float scale = 1.0f / std::sqrt(static_cast<float>(_meta.dh));
    if (request._pages) {
        ops::paged_self_attention(attn_out, q_rope, *request._pages, layer_idx, total_len, scale);
    } else {
        ops::self_attention(attn_out, q_rope, keys->slice(0, 0, total_len), values->slice(0, 0, total_len), scale);
    }

    // 2.6 Attention output projection
    // attn_out: [seqlen, nh, dh] -> [seqlen, nh * dh]
    tensor_t attn_out_flat = attn_out->view({seqlen, _meta.nh * _meta.dh});
    auto attn_proj = activation(_attn_proj_out, {seqlen, _meta.hs});
    ops::linear(attn_proj, attn_out_flat, _weights.attn_o_w[layer_idx], nullptr);

    // 2.7 残差连接 + 3. Post-attention norm (fused)
    ops::fused_add_rms_norm(x_norm, x, attn_proj, _weights.mlp_norm_w[layer_idx], _meta.epsilon);

    // 4. MLP
    // x_norm: [seqlen, hs]
    auto gate = activation(_gate, {seqlen, _meta.di});
    auto packed_mlp = _device_type == WGINFER_DEVICE_NVIDIA
        ? Tensor::joinRows({_weights.mlp_gate_w[layer_idx], _weights.mlp_up_w[layer_idx]})
        : nullptr;
    if (packed_mlp) {
        auto gate_up = activation(_gate_up, {seqlen, 2 * _meta.di});
        ops::linear(gate_up, x_norm, packed_mlp, nullptr);
        ops::swiglu_packed(gate, gate_up);
    } else {
        auto up = activation(_up, {seqlen, _meta.di});
        ops::linear(gate, x_norm, _weights.mlp_gate_w[layer_idx], nullptr);
        ops::linear(up, x_norm, _weights.mlp_up_w[layer_idx], nullptr);
        // SwiGLU is the last reader of the gate projection.
        ops::swiglu(gate, gate, up);
    }

    auto mlp_out = activation(_mlp_out, {seqlen, _meta.hs});
    ops::linear(mlp_out, gate, _weights.mlp_down_w[layer_idx], nullptr);

    // 5. 残差连接 + 下层(或输出) RMSNorm (fused)
    if (layer_idx + 1 < _meta.nlayer) {
        ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.attn_norm_w[layer_idx + 1], _meta.epsilon);
    } else if (output_rows == seqlen) {
        ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.out_norm_w, _meta.epsilon);
    } else {
        const size_t tail_start = seqlen - output_rows;
        ops::fused_add_rms_norm(x_norm->slice(0, 0, output_rows),
                                x->slice(0, tail_start, seqlen),
                                mlp_out->slice(0, tail_start, seqlen),
                                _weights.out_norm_w, _meta.epsilon);
    }
}

tensor_t Model::acquire_step_ids(size_t seqlen) {
    auto &ctx = core::context();
    ctx.setDevice(_device_type, _device_id);
    if (!_step_ids_workspace) {
        _step_ids_workspace = std::make_shared<core::StorageWorkspace>(ctx.runtime());
    }
    return Tensor::fromWorkspace(*_step_ids_workspace, {seqlen}, WGINFER_DTYPE_I64);
}

// 送入一批 token_ids, 输出每个位置对整个词表的logits
tensor_t Model::forward(tensor_t input_ids, size_t seqlen, size_t total_len) {
    std::lock_guard<std::mutex> lock(_execution);
    _default_request.check_append(seqlen);
    CHECK_ARGUMENT(total_len == _default_request._length + seqlen, "forward total_len must include the cached prefix");
    KVPageTable::Reservation temporary(_default_request._pages.get(), total_len);
    auto position_ids = acquire_step_ids(seqlen);
    return forward_with_output_rows(_default_request, input_ids, position_ids, seqlen, total_len, seqlen);
}

tensor_t Model::forward_with_output_rows(Request &request, const tensor_t &input_ids, const tensor_t &position_ids,
                                         size_t seqlen, size_t total_len, size_t output_rows) {
    _graph_needs_sync_from_default = true;
    // 1. Embedding
    auto x = activation(_x, {seqlen, _meta.hs});
    ops::embedding(x, input_ids, _weights.in_embed);

    // 2. 本轮所有层复用同一份 pos_ids（避免每层重复构造与拷贝）
    size_t start_pos = total_len - seqlen;
    if (seqlen == 1) {
        int64_t pos = static_cast<int64_t>(start_pos);
        position_ids->load(&pos);
    } else {
        std::vector<int64_t> pos_ids_q_host(seqlen);
        for (size_t i = 0; i < seqlen; ++i) {
            pos_ids_q_host[i] = static_cast<int64_t>(start_pos + i);
        }
        position_ids->load(pos_ids_q_host.data());
    }

    // RMSNorm and all its consumers use the default stream throughout this forward.
    if (!_norm_workspace) {
        _norm_workspace = std::make_shared<core::StorageWorkspace>(core::context().runtime());
    }
    auto x_norm = Tensor::fromWorkspace(*_norm_workspace, x->shape(), x->dtype());

    const auto writes = request._pages ? request._pages->writeRuns(start_pos, seqlen) :
                                        std::vector<KVWriteRun>{{0, start_pos, seqlen}};
    // 3. Transformer layers (pre-norm is initialized before layer 0; each layer fuses residual add + next norm).
    if (_meta.nlayer > 0) {
        ops::rms_norm(x_norm, x, _weights.attn_norm_w[0], _meta.epsilon);
        for (size_t i = 0; i < _meta.nlayer; ++i) {
            forward_transformer_block(request, i, x, x_norm, seqlen, total_len, output_rows, position_ids, writes);
        }
    } else {
        auto hidden = output_rows < seqlen ? x->slice(0, seqlen - output_rows, seqlen) : x;
        auto out_norm_dst = output_rows < seqlen ? x_norm->slice(0, 0, output_rows) : x_norm;
        ops::rms_norm(out_norm_dst, hidden, _weights.out_norm_w, _meta.epsilon);
    }

    auto norm_rows = output_rows < seqlen ? x_norm->slice(0, 0, output_rows) : x_norm;
    ensure_tensor(_logits, {output_rows, _meta.voc}, _meta.dtype);
    ops::linear(_logits, norm_rows, _weights.out_embed, nullptr);

    return _logits;
}

// 跑一次前向，只返回下一个token id
int64_t Model::infer(
    const int64_t *token_ids,
    size_t ntoken,
    int top_k,
    float top_p,
    float temperature) {
    return _default_request.infer(token_ids, ntoken, top_k, top_p, temperature);
}

int64_t Model::infer(Request &request, const int64_t *token_ids, size_t ntoken, int top_k,
                     float top_p, float temperature) {
    const bool greedy = (top_k == 1) || (temperature <= 0.0f);
    if (greedy && ntoken == 1 && _decode_graph && request._pages) {
        const size_t start_pos = request._length;
        const size_t total_len = start_pos + 1;
        const size_t page_size = _pool->pageSize();
        const size_t write_row =
            static_cast<size_t>(request._pages->ids().at(start_pos / page_size)) * page_size +
            (start_pos % page_size);
        if (auto token = _decode_graph->try_infer_greedy(
                _meta, _weights, *_pool, *request._pages, request._id, request._epoch,
                token_ids[0], start_pos, total_len, write_row, _graph_needs_sync_from_default)) {
            return *token;
        }
    }

    auto step_ids = acquire_step_ids(ntoken);
    step_ids->load(token_ids);

    // 确定序列长度
    size_t seqlen = ntoken;
    size_t total_len = request._length + seqlen;

    // 前向传播
    // Embedding consumes the token IDs on the default stream before the position upload.
    tensor_t logits = forward_with_output_rows(request, step_ids, step_ids, seqlen, total_len, 1);

    // 获取最后一个 token 的 logits
    tensor_t last_logits = logits->view({_meta.voc});

    if (greedy) {
        // Fast path: keep current argmax operator pipeline.
        ensure_tensor(_max_idx, {1}, WGINFER_DTYPE_I64);
        ensure_tensor(_max_val, {1}, _meta.dtype);
        ops::argmax(_max_idx, _max_val, last_logits);

        int64_t host_result = 0;
        const wginferMemcpyKind_t copy_kind =
            (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2H;
        wginfer::core::context().runtime().api()->memcpy_sync(
            &host_result, _max_idx->data(), sizeof(int64_t), copy_kind);
        return host_result;
    }

    // Sampling path: read last-step logits to host and apply top-k/top-p/temperature.
    const WginferRuntimeAPI *api = wginfer::core::context().runtime().api();
    std::vector<float> host_logits = models::tensor_to_host_f32(last_logits, api);
    return models::sample_from_logits(host_logits, top_k, top_p, temperature);
}

std::vector<int64_t> Model::infer_batch(const std::vector<BatchItem> &items) {
    if (items.empty()) {
        return {};
    }

    std::lock_guard<std::mutex> lock(_execution);
    std::unordered_set<const Request *> seen_requests;
    seen_requests.reserve(items.size());
    for (const auto &item : items) {
        CHECK_ARGUMENT(item.request != nullptr, "infer_batch: item.request must not be null");
        CHECK_ARGUMENT(&item.request->_model == this, "infer_batch: request does not belong to this model");
        CHECK_ARGUMENT(seen_requests.insert(item.request).second, "infer_batch: duplicate request in batch");
        CHECK_ARGUMENT(item.token_ids != nullptr, "infer_batch: item.token_ids must not be null");
        item.request->check_append(item.ntoken);
    }

    // Preserve the single-request fast path (including B=1 CUDA Graph decode).
    if (items.size() == 1 && items[0].compute_logits) {
        KVPageTable::Reservation appended(items[0].request->_pages.get(),
                                          items[0].request->_length + items[0].ntoken);
        const int64_t token = infer(*items[0].request, items[0].token_ids, items[0].ntoken,
                                    items[0].top_k, items[0].top_p, items[0].temperature);
        appended.commit();
        items[0].request->_length += items[0].ntoken;
        return {token};
    }

    // Non-paged fallback executes each request sequentially.
    if (!_pool) {
        std::vector<int64_t> results(items.size(), -1);
        for (size_t i = 0; i < items.size(); ++i) {
            const auto &item = items[i];
            if (item.compute_logits) {
                results[i] = infer(*item.request, item.token_ids, item.ntoken,
                                   item.top_k, item.top_p, item.temperature);
            } else {
                auto step_ids = acquire_step_ids(item.ntoken);
                step_ids->load(item.token_ids);
                forward_with_output_rows(*item.request, step_ids, step_ids,
                                         item.ntoken, item.request->_length + item.ntoken, 1);
            }
            item.request->_length += item.ntoken;
        }
        return results;
    }

    // Reserve KV pages atomically for every request before modifying caches or launching compute.
    std::vector<std::unique_ptr<KVPageTable::Reservation>> reservations;
    reservations.reserve(items.size());
    for (const auto &item : items) {
        reservations.push_back(std::make_unique<KVPageTable::Reservation>(
            item.request->_pages.get(), item.request->_length + item.ntoken));
    }

    // Pack decode requests (ntoken == 1) first, then prefill requests (ntoken > 1).
    std::vector<size_t> order;
    order.reserve(items.size());
    size_t num_decode = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].ntoken == 1) {
            order.push_back(i);
            ++num_decode;
        }
    }
    for (size_t i = 0; i < items.size(); ++i) {
        if (items[i].ntoken > 1) {
            order.push_back(i);
        }
    }

    const size_t page_size = _pool->pageSize();
    size_t total_tokens = 0;
    for (const auto &item : items) total_tokens += item.ntoken;

    std::vector<int64_t> input_ids_host;
    std::vector<int64_t> pos_ids_host;
    std::vector<int64_t> slot_mapping_host;
    input_ids_host.reserve(total_tokens);
    pos_ids_host.reserve(total_tokens);
    slot_mapping_host.reserve(total_tokens);

    std::vector<size_t> item_q_offset(items.size(), 0);
    std::vector<size_t> item_q_end(items.size(), 0);
    size_t max_pages = 0;
    size_t max_decode_total_len = 0;

    for (size_t pos = 0; pos < order.size(); ++pos) {
        const size_t orig = order[pos];
        const auto &item = items[orig];
        const auto &req = *item.request;
        const auto &pids = req._pages->ids();
        item_q_offset[orig] = input_ids_host.size();
        for (size_t t = 0; t < item.ntoken; ++t) {
            const size_t logical = req._length + t;
            const size_t phys_row = static_cast<size_t>(pids.at(logical / page_size)) * page_size +
                                    (logical % page_size);
            input_ids_host.push_back(item.token_ids[t]);
            pos_ids_host.push_back(static_cast<int64_t>(logical));
            slot_mapping_host.push_back(static_cast<int64_t>(phys_row));
        }
        item_q_end[orig] = input_ids_host.size() - 1;
        if (pos < num_decode) {
            max_pages = std::max(max_pages, pids.size());
            max_decode_total_len = std::max(max_decode_total_len, req._length + 1);
        }
    }

    std::vector<size_t> logit_orig_indices;
    logit_orig_indices.reserve(items.size());
    bool logits_are_identity = true;
    for (size_t orig = 0; orig < items.size(); ++orig) {
        if (items[orig].compute_logits) {
            if (item_q_end[orig] != logit_orig_indices.size()) {
                logits_are_identity = false;
            }
            logit_orig_indices.push_back(orig);
        }
    }
    const size_t num_logit_rows = logit_orig_indices.size();
    if (num_logit_rows != total_tokens) {
        logits_are_identity = false;
    }

    auto &ctx = core::context();
    ctx.setDevice(_device_type, _device_id);
    _graph_needs_sync_from_default = true;

    auto step_ids = acquire_step_ids(total_tokens);
    auto pos_ids = _batch_pos_ids.get({total_tokens}, WGINFER_DTYPE_I64, _device_type, _device_id);
    auto slot_mapping = _batch_slot_mapping.get({total_tokens}, WGINFER_DTYPE_I64, _device_type, _device_id);
    step_ids->load(input_ids_host.data());
    pos_ids->load(pos_ids_host.data());
    slot_mapping->load(slot_mapping_host.data());

    tensor_t page_tables_dev;
    tensor_t total_lens_dev;
    if (num_decode > 0) {
        std::vector<int32_t> pt_host(num_decode * max_pages, -1);
        std::vector<int32_t> tl_host(num_decode, 0);
        for (size_t d = 0; d < num_decode; ++d) {
            const auto &req = *items[order[d]].request;
            const auto &pids = req._pages->ids();
            std::copy(pids.begin(), pids.end(), pt_host.begin() + static_cast<ptrdiff_t>(d * max_pages));
            tl_host[d] = static_cast<int32_t>(req._length + 1);
        }
        page_tables_dev = _batch_page_tables.get({num_decode, max_pages}, WGINFER_DTYPE_I32, _device_type, _device_id);
        total_lens_dev = _batch_total_lens.get({num_decode}, WGINFER_DTYPE_I32, _device_type, _device_id);
        page_tables_dev->load(pt_host.data());
        total_lens_dev->load(tl_host.data());
    }

    auto x = activation(_x, {total_tokens, _meta.hs});
    ops::embedding(x, step_ids, _weights.in_embed);

    if (!_norm_workspace) {
        _norm_workspace = std::make_shared<core::StorageWorkspace>(ctx.runtime());
    }
    auto x_norm = Tensor::fromWorkspace(*_norm_workspace, x->shape(), x->dtype());

    const float scale = 1.0f / std::sqrt(static_cast<float>(_meta.dh));
    const size_t q_width = _meta.nh * _meta.dh;
    const size_t kv_width = _meta.nkvh * _meta.dh;

    if (_meta.nlayer > 0) {
        ops::rms_norm(x_norm, x, _weights.attn_norm_w[0], _meta.epsilon);
        for (size_t layer_idx = 0; layer_idx < _meta.nlayer; ++layer_idx) {
            ctx.setDevice(_device_type, _device_id);

            const auto &qw = _weights.attn_q_w[layer_idx];
            const auto &kw = _weights.attn_k_w[layer_idx];
            const auto &vw = _weights.attn_v_w[layer_idx];
            const auto qb = optional_bias(_weights.attn_q_b[layer_idx]);
            const auto kb = optional_bias(_weights.attn_k_b[layer_idx]);
            const auto vb = optional_bias(_weights.attn_v_b[layer_idx]);
            auto q_rope = activation(_q_rope, {total_tokens, _meta.nh, _meta.dh});
            const auto &keys = _pool->keys(layer_idx);
            const auto &values = _pool->values(layer_idx);

            auto weights = _device_type == WGINFER_DEVICE_NVIDIA ? Tensor::joinRows({qw, kw, vw}) : nullptr;
            auto bias = weights ? Tensor::joinRows({qb, kb, vb}) : nullptr;
            if (weights && (bias || (!qb && !kb && !vb))) {
                auto packed = activation(_qkv, {total_tokens, _meta.nh + 2 * _meta.nkvh, _meta.dh});
                ops::linear(packed->view({total_tokens, q_width + 2 * kv_width}), x_norm, weights, bias);
                ops::split_qkv_rope_paged(q_rope, keys, values, packed, pos_ids, slot_mapping, _meta.theta);
            } else {
                auto q_flat = activation(_q_flat, {total_tokens, q_width});
                auto k_flat = activation(_k_flat, {total_tokens, kv_width});
                auto v_flat = activation(_batch_v_flat, {total_tokens, kv_width});
                auto k_rope_tmp = activation(_batch_k_rope, {total_tokens, _meta.nkvh, _meta.dh});
                ops::linear(q_flat, x_norm, qw, qb);
                ops::linear(k_flat, x_norm, kw, kb);
                ops::linear(v_flat, x_norm, vw, vb);
                ops::rope(q_rope, q_flat->view(q_rope->shape()), pos_ids, _meta.theta);
                ops::rope(k_rope_tmp, k_flat->view(k_rope_tmp->shape()), pos_ids, _meta.theta);
                auto v_view = v_flat->view({total_tokens, _meta.nkvh, _meta.dh});
                if (_device_type == WGINFER_DEVICE_CPU) {
                    const size_t row_bytes = kv_width * keys->elementSize();
                    for (size_t t = 0; t < total_tokens; ++t) {
                        const size_t slot = static_cast<size_t>(slot_mapping_host[t]);
                        std::memcpy(keys->data() + slot * row_bytes, k_rope_tmp->data() + t * row_bytes, row_bytes);
                        std::memcpy(values->data() + slot * row_bytes, v_view->data() + t * row_bytes, row_bytes);
                    }
                } else {
                    for (size_t t = 0; t < total_tokens; ++t) {
                        const size_t slot = static_cast<size_t>(slot_mapping_host[t]);
                        ops::rearrange(keys->slice(0, slot, slot + 1), k_rope_tmp->slice(0, t, t + 1));
                        ops::rearrange(values->slice(0, slot, slot + 1), v_view->slice(0, t, t + 1));
                    }
                }
            }

            if (layer_idx + 1 == _meta.nlayer && num_logit_rows == 0) {
                continue;
            }

            auto attn_out = activation(_attn_out, {total_tokens, _meta.nh, _meta.dh});
            if (num_decode == 1) {
                const auto &req = *items[order[0]].request;
                ops::paged_self_attention(attn_out->slice(0, 0, 1), q_rope->slice(0, 0, 1),
                                          *req._pages, layer_idx, req._length + 1, scale);
            } else if (num_decode >= 2) {
                ops::batched_paged_decode_attention(
                    attn_out->slice(0, 0, num_decode), q_rope->slice(0, 0, num_decode),
                    keys, values, page_tables_dev, total_lens_dev,
                    page_size, max_decode_total_len, scale);
            }
            for (size_t p = num_decode; p < order.size(); ++p) {
                const size_t orig = order[p];
                const auto &item = items[orig];
                const size_t q_off = item_q_offset[orig];
                ops::paged_self_attention(
                    attn_out->slice(0, q_off, q_off + item.ntoken),
                    q_rope->slice(0, q_off, q_off + item.ntoken),
                    *item.request->_pages, layer_idx, item.request->_length + item.ntoken, scale);
            }

            auto attn_proj = activation(_attn_proj_out, {total_tokens, _meta.hs});
            ops::linear(attn_proj, attn_out->view({total_tokens, q_width}), _weights.attn_o_w[layer_idx], nullptr);
            ops::fused_add_rms_norm(x_norm, x, attn_proj, _weights.mlp_norm_w[layer_idx], _meta.epsilon);

            auto gate = activation(_gate, {total_tokens, _meta.di});
            auto packed_mlp = _device_type == WGINFER_DEVICE_NVIDIA
                ? Tensor::joinRows({_weights.mlp_gate_w[layer_idx], _weights.mlp_up_w[layer_idx]})
                : nullptr;
            if (packed_mlp) {
                auto gate_up = activation(_gate_up, {total_tokens, 2 * _meta.di});
                ops::linear(gate_up, x_norm, packed_mlp, nullptr);
                ops::swiglu_packed(gate, gate_up);
            } else {
                auto up = activation(_up, {total_tokens, _meta.di});
                ops::linear(gate, x_norm, _weights.mlp_gate_w[layer_idx], nullptr);
                ops::linear(up, x_norm, _weights.mlp_up_w[layer_idx], nullptr);
                ops::swiglu(gate, gate, up);
            }

            auto mlp_out = activation(_mlp_out, {total_tokens, _meta.hs});
            ops::linear(mlp_out, gate, _weights.mlp_down_w[layer_idx], nullptr);

            if (layer_idx + 1 < _meta.nlayer) {
                ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.attn_norm_w[layer_idx + 1], _meta.epsilon);
            } else {
                ops::fused_add_rms_norm(x_norm, x, mlp_out, _weights.out_norm_w, _meta.epsilon);
            }
        }
    } else if (num_logit_rows > 0) {
        ops::rms_norm(x_norm, x, _weights.out_norm_w, _meta.epsilon);
    }

    std::vector<int64_t> results(items.size(), -1);
    if (num_logit_rows > 0) {
        tensor_t norm_rows = x_norm;
        if (!logits_are_identity) {
            norm_rows = activation(_logits_in, {num_logit_rows, _meta.hs});
            for (size_t r = 0; r < num_logit_rows; ++r) {
                const size_t src_row = item_q_end[logit_orig_indices[r]];
                ops::rearrange(norm_rows->slice(0, r, r + 1), x_norm->slice(0, src_row, src_row + 1));
            }
        }

        ensure_tensor(_logits, {num_logit_rows, _meta.voc}, _meta.dtype);
        ops::linear(_logits, norm_rows, _weights.out_embed, nullptr);

        bool all_greedy = true;
        for (size_t orig : logit_orig_indices) {
            if (items[orig].top_k != 1 && items[orig].temperature > 0.0f) {
                all_greedy = false;
                break;
            }
        }

        const WginferRuntimeAPI *api = ctx.runtime().api();
        const wginferMemcpyKind_t copy_kind =
            (_device_type == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2H;
        if (all_greedy) {
            ensure_tensor(_max_idx, {num_logit_rows}, WGINFER_DTYPE_I64);
            ensure_tensor(_max_val, {num_logit_rows}, _meta.dtype);
            ops::argmax_rows(_max_idx, _max_val, _logits);
            std::vector<int64_t> host_ids(num_logit_rows, 0);
            api->memcpy_sync(host_ids.data(), _max_idx->data(), num_logit_rows * sizeof(int64_t), copy_kind);
            for (size_t r = 0; r < num_logit_rows; ++r) {
                results[logit_orig_indices[r]] = host_ids[r];
            }
        } else {
            ensure_tensor(_max_idx, {1}, WGINFER_DTYPE_I64);
            ensure_tensor(_max_val, {1}, _meta.dtype);
            for (size_t r = 0; r < num_logit_rows; ++r) {
                const size_t orig = logit_orig_indices[r];
                const auto &item = items[orig];
                tensor_t row_logits = _logits->slice(0, r, r + 1)->view({_meta.voc});
                if (item.top_k == 1 || item.temperature <= 0.0f) {
                    ops::argmax(_max_idx, _max_val, row_logits);
                    int64_t host_result = 0;
                    api->memcpy_sync(&host_result, _max_idx->data(), sizeof(int64_t), copy_kind);
                    results[orig] = host_result;
                } else {
                    std::vector<float> host_logits = models::tensor_to_host_f32(row_logits, api);
                    results[orig] = models::sample_from_logits(host_logits, item.top_k, item.top_p, item.temperature);
                }
            }
        }
    }

    for (auto &res : reservations) {
        res->commit();
    }
    for (const auto &item : items) {
        item.request->_length += item.ntoken;
    }
    return results;
}

} // namespace wginfer::models::qwen2
