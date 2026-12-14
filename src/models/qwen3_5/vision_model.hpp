#pragma once

#include "../../tensor/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace wginfer::models::qwen3_5 {

struct VisionMeta {
    wginferDataType_t dtype = WGINFER_DTYPE_BF16;
    size_t depth = 24;
    size_t hidden_size = 1024;
    size_t intermediate_size = 4096;
    size_t num_heads = 16;
    size_t in_channels = 3;
    size_t patch_size = 16;
    size_t temporal_patch_size = 2;
    size_t spatial_merge_size = 2;
    size_t out_hidden_size = 2048;
    size_t num_position_embeddings = 2304;
    float layer_norm_eps = 1e-6f;
    float rope_theta = 10000.0f;
};

struct VisionWeights {
    tensor_t patch_embed_w;
    tensor_t patch_embed_b;
    tensor_t pos_embed_w;
    tensor_t merger_norm_w;
    tensor_t merger_norm_b;
    tensor_t merger_fc1_w;
    tensor_t merger_fc1_b;
    tensor_t merger_fc2_w;
    tensor_t merger_fc2_b;

    std::vector<tensor_t> norm1_w;
    std::vector<tensor_t> norm1_b;
    std::vector<tensor_t> norm2_w;
    std::vector<tensor_t> norm2_b;
    std::vector<tensor_t> attn_qkv_w;
    std::vector<tensor_t> attn_qkv_b;
    std::vector<tensor_t> attn_proj_w;
    std::vector<tensor_t> attn_proj_b;
    std::vector<tensor_t> mlp_fc1_w;
    std::vector<tensor_t> mlp_fc1_b;
    std::vector<tensor_t> mlp_fc2_w;
    std::vector<tensor_t> mlp_fc2_b;
};

class VisionModel {
private:
    VisionMeta _meta;
    VisionWeights _weights;
    wginferDeviceType_t _device_type;
    int _device_id;

    mutable TensorBuffer _buf_hidden;
    mutable TensorBuffer _buf_norm;
    mutable TensorBuffer _buf_qkv;
    mutable TensorBuffer _buf_q;
    mutable TensorBuffer _buf_k;
    mutable TensorBuffer _buf_v;
    mutable TensorBuffer _buf_attn_out;
    mutable TensorBuffer _buf_proj;
    mutable TensorBuffer _buf_mlp_mid;
    mutable TensorBuffer _buf_merger_fc1;
    mutable TensorBuffer _buf_interp_indices;
    mutable TensorBuffer _buf_interp_weights;
    mutable TensorBuffer _buf_cos_half;
    mutable TensorBuffer _buf_sin_half;
    mutable TensorBuffer _buf_tile_seg_start;
    mutable TensorBuffer _buf_tile_seg_end;
    mutable TensorBuffer _buf_tile_q_start;

    tensor_t scratch(TensorBuffer &buffer, const std::vector<size_t> &shape, wginferDataType_t dtype) const;

public:
    VisionModel(const VisionMeta &meta, wginferDeviceType_t device_type, int device_id);
    ~VisionModel() = default;

    VisionModel(const VisionModel &) = delete;
    VisionModel &operator=(const VisionModel &) = delete;
    VisionModel(VisionModel &&) = delete;
    VisionModel &operator=(VisionModel &&) = delete;

    const VisionMeta &meta() const;
    wginferDeviceType_t deviceType() const;
    int deviceId() const;

    void setWeight(const std::string &name, tensor_t tensor);
    void setBlockWeight(const std::string &name, size_t block_idx, tensor_t tensor);

    tensor_t forward(tensor_t pixel_values, const int64_t *grid_thw, size_t num_entries);
};

} // namespace wginfer::models::qwen3_5
