#pragma once

#include "decode_graph.hpp"
#include "../../ops/argmax/op.hpp"
#include "../../ops/causal_conv1d/op.hpp"
#include "../../ops/embedding/op.hpp"
#include "../../ops/gated_rms_norm/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../ops/linear_attention/op.hpp"
#include "../../ops/linear_attn_gates/op.hpp"
#include "../../ops/linear_attn_qkv/op.hpp"
#include "../../ops/mul_sigmoid/op.hpp"
#include "../../ops/rms_norm/op.hpp"
#include "../../ops/rope_partial/op.hpp"
#include "../../ops/self_attention/op.hpp"
#include "../../ops/swiglu/op.hpp"
#include "../../tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace wginfer::models::qwen3_5 {

enum class LayerType {
    LinearAttention = 0,
    FullAttention = 1,
};

struct ModelMeta {
    wginferDataType_t dtype;
    size_t nlayer;
    size_t hs;
    size_t nh;
    size_t nkvh;
    size_t dh;
    size_t di;
    size_t maxseq;
    size_t voc;
    float epsilon;
    float theta;
    int64_t end_token;
    bool tie_word_embeddings;
    int full_attention_interval;
    size_t linear_num_key_heads;
    size_t linear_num_value_heads;
    size_t linear_key_head_dim;
    size_t linear_value_head_dim;
    size_t linear_conv_kernel_dim;
    float partial_rotary_factor;
    bool mrope_interleaved = true;
    size_t mrope_section_t = 11;
    size_t mrope_section_h = 11;
    size_t mrope_section_w = 10;
};

struct ModelWeights {
    tensor_t in_embed;
    tensor_t out_embed;
    tensor_t out_norm_w;

    std::vector<tensor_t> attn_norm_w;
    std::vector<tensor_t> mlp_norm_w;
    std::vector<tensor_t> mlp_gate_w;
    std::vector<tensor_t> mlp_up_w;
    std::vector<tensor_t> mlp_down_w;

    std::vector<tensor_t> full_attn_q_w;
    std::vector<tensor_t> full_attn_k_w;
    std::vector<tensor_t> full_attn_v_w;
    std::vector<tensor_t> full_attn_o_w;
    std::vector<tensor_t> full_attn_q_norm_w;
    std::vector<tensor_t> full_attn_k_norm_w;

    std::vector<tensor_t> linear_attn_qkv_w;
    std::vector<tensor_t> linear_attn_z_w;
    std::vector<tensor_t> linear_attn_o_w;
    std::vector<tensor_t> linear_attn_a_w;
    std::vector<tensor_t> linear_attn_b_w;
    std::vector<tensor_t> linear_attn_norm_w;
    std::vector<tensor_t> linear_attn_dt_bias;
    std::vector<tensor_t> linear_attn_a_log;
    std::vector<tensor_t> linear_attn_conv_w;
};

struct LinearPreparedTensors {
    tensor_t q;
    tensor_t k;
    tensor_t v;
    tensor_t z;
    tensor_t g;
    tensor_t beta;
};

struct LinearProjectedTensors {
    tensor_t qkv;
    tensor_t z;
    tensor_t a;
    tensor_t b;
};

struct FullProjectedTensors {
    tensor_t q_proj;
    tensor_t k_proj;
    tensor_t v_proj;
};



class Model {
private:
    ModelMeta _meta;
    ModelWeights _weights;
    std::vector<LayerType> _layer_types;
    wginferDeviceType_t _device_type;
    int _device_id;
    size_t _cache_len;
    int64_t _rope_delta;

    std::vector<tensor_t> _full_k_cache;
    std::vector<tensor_t> _full_v_cache;
    std::vector<size_t> _full_cache_capacity;
    std::vector<tensor_t> _linear_recurrent_state;
    std::vector<tensor_t> _linear_qkv_history_gpu;
    std::vector<size_t> _linear_qkv_history_rows;
    std::unique_ptr<DecodeGraph> _decode_graph;
    bool _graph_needs_sync_from_default = true;

    mutable TensorBuffer _buf_input_ids;
    mutable TensorBuffer _buf_mrope_pos;
    mutable TensorBuffer _buf_x;
    mutable TensorBuffer _buf_x_norm;
    mutable TensorBuffer _buf_scratch_a;
    mutable TensorBuffer _buf_scratch_b;
    mutable TensorBuffer _buf_scratch_c;
    mutable TensorBuffer _buf_scratch_d;
    mutable TensorBuffer _buf_scratch_e;
    mutable TensorBuffer _buf_scratch_f;
    mutable TensorBuffer _buf_scratch_g;
    mutable TensorBuffer _buf_scratch_h;
    mutable TensorBuffer _buf_lin_a;
    mutable TensorBuffer _buf_lin_b;
    mutable TensorBuffer _buf_lin_g;
    mutable TensorBuffer _buf_lin_beta;
    mutable TensorBuffer _buf_logits;
    mutable TensorBuffer _buf_max_idx;
    mutable TensorBuffer _buf_max_val;
    mutable TensorBuffer _buf_argmax_ws;

    tensor_t makeTensor(const std::vector<size_t> &shape, wginferDataType_t dtype) const;
    tensor_t scratch(TensorBuffer &buffer, const std::vector<size_t> &shape, wginferDataType_t dtype) const;
    std::vector<float> tensorToHostF32(tensor_t tensor) const;
    tensor_t hostF32ToTensor(
        const std::vector<float> &values,
        const std::vector<size_t> &shape,
        wginferDataType_t dtype) const;
    LinearProjectedTensors projectLinearAttentionInputs(tensor_t x_norm, size_t seqlen, size_t layer_idx) const;
    FullProjectedTensors projectFullAttentionInputs(tensor_t x_norm, size_t seqlen, size_t layer_idx) const;
    LinearPreparedTensors prepareLinearInputs(
        tensor_t mixed_qkv,
        tensor_t z,
        tensor_t a,
        tensor_t b,
        size_t seqlen,
        size_t layer_idx) const;

    void appendToCache(tensor_t cache, tensor_t values, size_t start_pos) const;
    void ensureFullAttentionCacheCapacity(
        size_t layer_idx,
        size_t required_rows,
        size_t preserved_rows);
    tensor_t finalLogitsFromHidden(tensor_t x_norm, size_t seqlen, size_t output_rows) const;
    tensor_t applyFullAttentionGate(tensor_t attn_flat, tensor_t gate, size_t seqlen) const;
    void runMLPBlock(tensor_t x, tensor_t x_norm, size_t layer_idx, size_t output_rows) const;
    void prefillDecoderLayer(
        tensor_t x,
        tensor_t x_norm,
        size_t layer_idx,
        size_t start_pos,
        size_t output_rows,
        const int64_t *mrope_pos_host,
        const int64_t *mrope_pos_dev);
    void decodeDecoderLayer(
        tensor_t x,
        tensor_t x_norm,
        size_t layer_idx,
        size_t start_pos,
        int64_t rope_pos);

    tensor_t prefillLinearAttentionLayer(tensor_t x_norm, size_t layer_idx);
    tensor_t decodeLinearAttentionLayer(tensor_t x_norm, size_t layer_idx);
    tensor_t prefillFullAttentionLayer(
        tensor_t x_norm,
        size_t layer_idx,
        size_t start_pos,
        const int64_t *mrope_pos_host,
        const int64_t *mrope_pos_dev);
    tensor_t decodeFullAttentionLayer(
        tensor_t x_norm,
        size_t layer_idx,
        size_t start_pos,
        int64_t rope_pos);
    tensor_t prefillLogitsFromHidden(
        tensor_t x,
        size_t ntoken,
        size_t output_rows,
        const int64_t *mrope_pos_host,
        size_t mrope_pos_len);
    tensor_t prefillLogits(const int64_t *token_ids, size_t ntoken, size_t output_rows);
    tensor_t prefillLogitsEmbeds(
        tensor_t inputs_embeds,
        size_t output_rows,
        const int64_t *position_ids_3d,
        size_t position_ids_len);
    tensor_t decodeOneTokenLogits(int64_t token_id);

    int64_t greedyNextToken(tensor_t logits) const;

public:
    Model(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        wginferDeviceType_t device_type,
        int device_id);
    ~Model();

    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;
    Model(Model &&) = delete;
    Model &operator=(Model &&) = delete;

    const ModelMeta &meta() const;
    const std::vector<LayerType> &layerTypes() const;
    wginferDeviceType_t deviceType() const;
    int deviceId() const;
    ModelWeights &weights();
    const ModelWeights &weights() const;

    void setWeight(const std::string &name, tensor_t tensor);
    void setLayerWeight(const std::string &name, size_t layer_idx, tensor_t tensor);

    void reset_cache();
    size_t cacheLen() const;
    int64_t ropeDelta() const;
    tensor_t buildMultimodalEmbeds(
        const int64_t *token_ids,
        size_t ntoken,
        tensor_t image_embeds = nullptr,
        int64_t image_token_id = -1,
        tensor_t video_embeds = nullptr,
        int64_t video_token_id = -1) const;
    tensor_t forwardLogits(const int64_t *token_ids, size_t ntoken);
    tensor_t forwardLogitsEmbeds(
        tensor_t inputs_embeds,
        const int64_t *position_ids_3d = nullptr,
        size_t position_ids_len = 0,
        int64_t rope_delta = 0);
    int64_t infer(
        const int64_t *token_ids,
        size_t ntoken,
        int top_k = 1,
        float top_p = 1.0f,
        float temperature = 1.0f);
    int64_t inferEmbeds(
        tensor_t inputs_embeds,
        const int64_t *position_ids_3d = nullptr,
        size_t position_ids_len = 0,
        int64_t rope_delta = 0,
        int top_k = 1,
        float top_p = 1.0f,
        float temperature = 1.0f);
};

} // namespace wginfer::models::qwen3_5
