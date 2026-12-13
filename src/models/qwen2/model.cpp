#include "model.hpp"
#include "../../core/wginfer_core.hpp"
#include "../../device/runtime_api.hpp"
#include "../../ops/add/op.hpp"
#include "../../utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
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

int64_t argmax_host(const std::vector<float> &vals) {
    ASSERT(!vals.empty(), "argmax_host: input must not be empty");
    size_t best = 0;
    for (size_t i = 1; i < vals.size(); ++i) {
        if (vals[i] > vals[best]) {
            best = i;
        }
    }
    return static_cast<int64_t>(best);
}

std::vector<float> logits_to_host_f32(tensor_t logits, const WginferRuntimeAPI *api) {
    const size_t n = logits->numel();
    const wginferMemcpyKind_t copy_kind =
        (logits->deviceType() == WGINFER_DEVICE_CPU) ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2H;
    std::vector<float> out(n);
    switch (logits->dtype()) {
    case WGINFER_DTYPE_F32: {
        api->memcpy_sync(out.data(), logits->data(), n * sizeof(float), copy_kind);
        break;
    }
    case WGINFER_DTYPE_F16: {
        std::vector<wginfer::fp16_t> tmp(n);
        api->memcpy_sync(tmp.data(), logits->data(), n * sizeof(wginfer::fp16_t), copy_kind);
        for (size_t i = 0; i < n; ++i) {
            out[i] = wginfer::utils::cast<float>(tmp[i]);
        }
        break;
    }
    case WGINFER_DTYPE_BF16: {
        std::vector<wginfer::bf16_t> tmp(n);
        api->memcpy_sync(tmp.data(), logits->data(), n * sizeof(wginfer::bf16_t), copy_kind);
        for (size_t i = 0; i < n; ++i) {
            out[i] = wginfer::utils::cast<float>(tmp[i]);
        }
        break;
    }
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(logits->dtype());
    }
    return out;
}

int64_t sample_from_logits(
    const std::vector<float> &logits,
    int top_k,
    float top_p,
    float temperature) {
    ASSERT(!logits.empty(), "sample_from_logits: logits must not be empty");

    if (temperature <= 0.0f) {
        return argmax_host(logits);
    }

    const size_t vocab = logits.size();
    if (top_k <= 0 || top_k > static_cast<int>(vocab)) {
        top_k = static_cast<int>(vocab);
    }
    if (top_p <= 0.0f || top_p > 1.0f) {
        top_p = 1.0f;
    }

    if (top_k == 1 && top_p >= 1.0f) {
        return argmax_host(logits);
    }

    std::vector<int> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0);
    auto by_logit_desc = [&logits](int a, int b) { return logits[a] > logits[b]; };
    // 对idx根据logit的值进行排序，a和b是idx中的元素
    if (top_k < static_cast<int>(vocab)) {
        //  [first, last) 范围里挑选出“应该排在最前面的那一批元素”，把它们放进 [first, middle)，
        std::partial_sort(idx.begin(), idx.begin() + top_k, idx.end(), by_logit_desc);
        idx.resize(top_k);
    } else {
        std::sort(idx.begin(), idx.end(), by_logit_desc);
    }

    // temperature < 1时，分数差距被放大，分布更尖；>1时，分数差距被缩小，分布更平
    const float inv_temp = 1.0f / temperature;
    float max_scaled = -std::numeric_limits<float>::infinity();
    for (int i : idx) {
        max_scaled = std::max(max_scaled, logits[i] * inv_temp);
    }

    // 用softmax将logits[i]从原始分数映射成可采样权重
    std::vector<double> probs(idx.size(), 0.0);
    double total = 0.0;
    for (size_t i = 0; i < idx.size(); ++i) {
        double p = std::exp(static_cast<double>(logits[idx[i]] * inv_temp - max_scaled));
        if (!std::isfinite(p) || p < 0.0) {
            p = 0.0;
        }
        probs[i] = p;
        total += p;
    }
    if (total <= 0.0) {
        return static_cast<int64_t>(idx.front());
    }

    if (top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i] / total;
            keep = i + 1;
            if (cum >= static_cast<double>(top_p)) {
                break;
            }
        }
        keep = std::max<size_t>(keep, 1);
        idx.resize(keep);
        probs.resize(keep);
    }

    thread_local std::mt19937 rng(std::random_device{}());
    // 根据一组权重，按概率随机返回某个整数下标。
    std::discrete_distribution<int> dist(probs.begin(), probs.end());
    int chosen = dist(rng);
    return static_cast<int64_t>(idx[static_cast<size_t>(chosen)]);
}

} // namespace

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
    std::vector<float> host_logits = logits_to_host_f32(last_logits, api);
    return sample_from_logits(host_logits, top_k, top_p, temperature);
}

} // namespace wginfer::models::qwen2
