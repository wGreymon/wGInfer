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
    size_t row_stride = 0,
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
    size_t packed_qkv_stride = 0,
    wginferStream_t stream = nullptr);

void full_attn_prep_decode_device(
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
    size_t nh,
    size_t nkvh,
    size_t dh,
    size_t rotary_dim,
    const size_t *start_pos_ptr,
    float eps,
    float theta,
    wginferStream_t stream = nullptr);

void split_linear_qkvzab(
    std::byte *qkv_out,
    std::byte *z_out,
    std::byte *a_out,
    std::byte *b_out,
    const std::byte *packed,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t qkv_dim,
    size_t z_dim,
    size_t a_dim,
    size_t b_dim,
    wginferStream_t stream = nullptr);

void linear_attn_decode_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float eps,
    float q_scale,
    wginferStream_t stream = nullptr);

void linear_attn_prefill_prep(
    std::byte *out_q,
    std::byte *out_k,
    std::byte *out_v,
    std::byte *out_g,
    std::byte *out_beta,
    std::byte *conv_state,
    const std::byte *qkv_in,
    const std::byte *a_in,
    const std::byte *b_in,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t seqlen,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    size_t row_stride,
    float eps,
    float q_scale,
    wginferStream_t stream = nullptr);

bool try_linear_attn_decode_fused(
    std::byte *out_gated,
    std::byte *conv_state,
    std::byte *recurrent_state,
    const std::byte *qkv_cur,
    const std::byte *z_cur,
    const std::byte *a_cur,
    const std::byte *b_cur,
    const std::byte *conv_w,
    const std::byte *a_log,
    const std::byte *dt_bias,
    const std::byte *norm_w,
    wginferDataType_t dtype,
    wginferDataType_t a_log_dtype,
    wginferDataType_t dt_bias_dtype,
    size_t key_heads,
    size_t value_heads,
    size_t key_dim,
    size_t value_dim,
    size_t kernel_size,
    float qk_eps,
    float q_scale,
    float norm_eps,
    wginferStream_t stream = nullptr);

bool try_decode_gemv_swiglu(
    std::byte *out,
    const std::byte *x,
    const std::byte *gate_up_w,
    wginferDataType_t dtype,
    size_t di,
    size_t K,
    wginferStream_t stream = nullptr);

bool try_decode_gemv_add_rms_norm(
    std::byte *x_norm_out,
    std::byte *residual,
    const std::byte *x_in,
    const std::byte *weight,
    const std::byte *norm_w,
    std::byte *sync_ws,
    wginferDataType_t dtype,
    size_t N,
    size_t K,
    float eps,
    wginferStream_t stream = nullptr);

bool try_decode_gemv(
    std::byte *out,
    const std::byte *x,
    const std::byte *weight,
    wginferDataType_t dtype,
    size_t N,
    size_t K,
    wginferStream_t stream = nullptr);

size_t decode_gemv_argmax_workspace_bytes();

bool try_decode_gemv_argmax(
    int64_t *max_idx_out,
    const std::byte *x,
    const std::byte *weight,
    std::byte *workspace,
    wginferDataType_t dtype,
    size_t vocab,
    size_t K,
    wginferStream_t stream = nullptr);

} // namespace wginfer::models::qwen3_5::nvidia
