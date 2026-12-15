#pragma once

#include "wginfer.h"

#include <cstddef>
#include <cstdint>

namespace wginfer::models::qwen3_5::nvidia {

inline constexpr int kVisionAttnBQ = 16;
inline constexpr int kVisionAttnBK = 32;

void vision_add_pos_embed(
    std::byte *hidden,
    const std::byte *pos_embed_w,
    const int32_t *interp_indices,
    const float *interp_weights,
    wginferDataType_t dtype,
    size_t num_patches,
    size_t hidden_size,
    wginferStream_t stream = nullptr);

void vision_layer_norm(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    wginferDataType_t dtype,
    size_t rows,
    size_t cols,
    float eps,
    wginferStream_t stream = nullptr);

void vision_qkv_rope(
    std::byte *q_out,
    std::byte *k_out,
    std::byte *v_out,
    const std::byte *qkv_in,
    const float *cos_half,
    const float *sin_half,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t num_heads,
    size_t head_dim,
    wginferStream_t stream = nullptr);

void vision_varlen_attention(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const int32_t *tile_seg_start,
    const int32_t *tile_seg_end,
    const int32_t *tile_q_start,
    size_t num_q_tiles,
    wginferDataType_t dtype,
    size_t num_heads,
    size_t head_dim,
    float scale,
    wginferStream_t stream = nullptr);

void vision_gelu(
    std::byte *data,
    wginferDataType_t dtype,
    size_t numel,
    bool approximate_tanh,
    wginferStream_t stream = nullptr);

void scatter_rows(
    std::byte *dst,
    const std::byte *src,
    const int64_t *dst_rows,
    size_t num_rows,
    size_t row_bytes,
    wginferStream_t stream = nullptr);

} // namespace wginfer::models::qwen3_5::nvidia
