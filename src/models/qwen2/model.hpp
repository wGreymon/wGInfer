#pragma once

#include "decode_graph.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../kv_cache/page_pool.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../tensor/tensor.hpp"

#include <atomic>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace wginfer::models::qwen2 {

// 模型元数据
struct ModelMeta {
    wginferDataType_t dtype;
    size_t nlayer;     // 层数， 决定要跑多少层  28
    size_t hs;         // hidden size    1536 q_proj= hidden_size = num_head * head_dimension
    size_t nh;         // num heads   12
    size_t nkvh;       // num kv heads      2
    size_t dh;         // head dimension， 与nh、nkvh共同决定attention的head结构  128
    size_t di;         // intermediate size， 决定MLP中间层的大小，是FFN/MLP内部临时扩张后的维度   8960
    size_t maxseq;     // max sequence length，一次对话最多多少个prompt，决定kvcache的大小 131072，决定上下文窗口的上限
    size_t voc;        // vocabulary size， 决定embedding的长度   151936
    float epsilon;     // RMS norm epsilon
    float theta;       // RoPE theta
    int64_t end_token; // end token id    151643
};

// 模型权重
struct ModelWeights {
    // global 权重，全模型只有一份
    tensor_t in_embed;   // [voc, hs] embedding词表 model.embed_tokens.weight : [151936, 1536]
    tensor_t out_embed;  // [voc, hs] lm_head.weight : [151936, 1536]
    tensor_t out_norm_w; // [hs]   model.norm.weight : [1536]

    // 每层的权重
    // qwen2一层大致包括：attention norm；q/k/v/o四个投影；mlp norm；gate/up/down三个mlp投影
    // 层间主干张量始终是 [4, 1536]
    // attention 内部会展开成 [4, 12, 128] / [4, 2, 128]
    // 以一个token=4的prompt为例，层间主干张量始终是 [4, 1536]
    // attention 内部会展开成 [4, 12, 128] / [4, 2, 128]
    // FFN 内部会扩成 [4, 8960]FFN 内部会扩成 [4, 8960]
    std::vector<tensor_t> attn_norm_w; // [nlayer] x [hs]     input_layernorm.weight : [1536]
    std::vector<tensor_t> attn_q_w;    // [nlayer] x [nh * dh, hs]      q_proj.weight : [1536, 1536]
    std::vector<tensor_t> attn_q_b;    // [nlayer] x [nh * dh] (可能为空)      q_proj.bias : [1536]
    std::vector<tensor_t> attn_k_w;    // [nlayer] x [nkvh * dh, hs]         k_proj.weight : [256, 1536]
    std::vector<tensor_t> attn_k_b;    // [nlayer] x [nkvh * dh] (可能为空)     k_proj.bias : [256]
    std::vector<tensor_t> attn_v_w;    // [nlayer] x [nkvh * dh, hs]         v_proj.weight : [256, 1536]
    std::vector<tensor_t> attn_v_b;    // [nlayer] x [nkvh * dh] (可能为空)   v_proj.bias : [256]
    std::vector<tensor_t> attn_o_w;    // [nlayer] x [hs, nh * dh]         o_proj.weight : [1536, 1536]

    std::vector<tensor_t> mlp_norm_w; // [nlayer] x [hs]        post_attention_layernorm.weight : [1536]
    std::vector<tensor_t> mlp_gate_w; // [nlayer] x [di, hs]       gate_proj.weight : [8960, 1536]
    std::vector<tensor_t> mlp_up_w;   // [nlayer] x [di, hs]    up_proj.weight : [8960, 1536]
    std::vector<tensor_t> mlp_down_w; // [nlayer] x [hs, di]       down_proj.weight : [1536, 8960]
};

struct KVCacheStats {
    size_t cached_tokens;
    size_t reserved_bytes; // Physical K/V storage across all layers, shared for a paged pool
};

class Model;

// A request uses one model's weights and execution workspace. The model must outlive it.
class Request {
    friend class Model;
    Model &_model;
    std::vector<tensor_t> _keys, _values;
    std::unique_ptr<KVPageTable> _pages;
    size_t _length = 0;
    uint64_t _id = 0;
    uint64_t _epoch = 0;

    explicit Request(Model &model);
    void check_append(size_t count) const;

public:
    Request(const Request &) = delete;
    Request &operator=(const Request &) = delete;
    int64_t infer(const int64_t *ids, size_t count, int top_k = 1, float top_p = 1, float temperature = 1);
    void reset_cache();
    KVCacheStats kv_cache_stats() const;
    std::vector<int32_t> page_ids() const;
};

struct BatchItem {
    Request *request = nullptr;
    const int64_t *token_ids = nullptr;
    size_t ntoken = 0;
    int top_k = 1;
    float top_p = 1.0f;
    float temperature = 1.0f;
    bool compute_logits = true;
};

// 模型类
class Model {
    friend class Request;
private:
    ModelMeta _meta;
    ModelWeights _weights;
    wginferDeviceType_t _device_type;
    int _device_id;

    std::mutex _execution;
    std::shared_ptr<KVPagePool> _pool;
    std::unique_ptr<DecodeGraph> _decode_graph;
    bool _graph_needs_sync_from_default = true;
    Request _default_request;

    // 临时张量（避免重复分配）
    TensorBuffer _x;         // 当前隐藏状态 [seqlen, hs]
    std::shared_ptr<core::StorageWorkspace> _norm_workspace;
    TensorBuffer _q_flat;    // [seqlen, nh * dh]
    TensorBuffer _k_flat;    // [seqlen, nkvh * dh]
    TensorBuffer _qkv;       // Packed projection [seqlen, nh + 2 * nkvh, dh]
    TensorBuffer _q_rope;    // [seqlen, nh, dh]
    TensorBuffer _attn_out;      // Attention 输出 [seqlen, nh, dh]
    TensorBuffer _attn_proj_out; // Attention 投影输出 [seqlen, hs]
    TensorBuffer _gate;          // gate projection, then SwiGLU output [seqlen, di]
    TensorBuffer _up;            // MLP up [seqlen, di]
    TensorBuffer _gate_up;       // Packed gate+up projection [seqlen, 2 * di]
    TensorBuffer _mlp_out;       // MLP 输出 [seqlen, hs]
    tensor_t _logits;        // 输出 logits [output_rows, voc]
    TensorBuffer _logits_in; // 收集需要计算 logits 的隐状态 [L, hs]
    TensorBuffer _batch_v_flat;
    TensorBuffer _batch_k_rope;
    TensorBuffer _batch_pos_ids;
    TensorBuffer _batch_slot_mapping;
    TensorBuffer _batch_page_tables;
    TensorBuffer _batch_total_lens;
    std::shared_ptr<core::StorageWorkspace> _step_ids_workspace;
    tensor_t _max_idx;       // argmax 索引缓存 [1]
    tensor_t _max_val;       // argmax 值缓存 [1]

    // 前向传播辅助函数
    tensor_t activation(TensorBuffer &buffer, const std::vector<size_t> &shape);
    tensor_t acquire_step_ids(size_t seqlen);
    int64_t infer(Request &request, const int64_t *ids, size_t count, int top_k, float top_p, float temperature);
    tensor_t forward_with_output_rows(Request &request, const tensor_t &input_ids, const tensor_t &position_ids,
                                      size_t seqlen, size_t total_len, size_t output_rows);
    void ensure_tensor(tensor_t &tensor, const std::vector<size_t> &shape, wginferDataType_t dtype);
    void forward_transformer_block(Request &request, size_t layer_idx, const tensor_t &x, const tensor_t &x_norm,
                                   size_t seqlen, size_t total_len, size_t output_rows, tensor_t pos_ids_q,
                                   const std::vector<KVWriteRun> &writes);

public:
    Model(const ModelMeta &meta, wginferDeviceType_t device_type, int device_id,
          std::optional<size_t> page_size = std::nullopt, size_t pool_pages = 0);
    const KVPagePool *kv_pool() const { return _pool.get(); }
    ~Model();

    ModelWeights &weights() { return _weights; }
    const ModelWeights &weights() const { return _weights; }
    const ModelMeta &meta() const { return _meta; }

    void setWeight(const std::string &name, tensor_t tensor);
    void setLayerWeight(const std::string &name, size_t layer_idx, tensor_t tensor);

    // 前向传播：返回 logits
    tensor_t forward(tensor_t input_ids, size_t seqlen, size_t total_len);

    // 推理：生成下一个 token
    int64_t infer(
        const int64_t *token_ids,
        size_t ntoken,
        int top_k = 1,
        float top_p = 1.0f,
        float temperature = 1.0f);

    std::vector<int64_t> infer_batch(const std::vector<BatchItem> &items);

    std::unique_ptr<Request> create_request();

    // 重置 KV Cache
    void reset_cache();
    KVCacheStats kv_cache_stats() const;
};

} // namespace wginfer::models::qwen2
