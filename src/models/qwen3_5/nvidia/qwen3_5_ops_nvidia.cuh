#pragma once

#include "wginfer.h"

#include <cstddef>

namespace wginfer::models::qwen3_5::nvidia {

void causal_conv1d_init_state(
    std::byte *conv_state,
    const std::byte *qkv_in,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t channels,
    size_t kernel_size,
    wginferStream_t stream = nullptr);

void causal_conv1d_step(
    std::byte *out,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *weight,
    wginferDataType_t dtype,
    size_t channels,
    size_t kernel_size,
    wginferStream_t stream = nullptr);

void full_attn_prep(
    std::byte *q_out,
    std::byte *gate_out,
    std::byte *k_cache,
    std::byte *v_cache,
    const std::byte *q_proj,
    const std::byte *k_proj,
    const std::byte *v_proj,
    const std::byte *q_norm_w,
    const std::byte *k_norm_w,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    size_t start_pos,
    float eps,
    float theta,
    wginferStream_t stream = nullptr);

} // namespace wginfer::models::qwen3_5::nvidia
