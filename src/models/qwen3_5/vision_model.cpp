#include "vision_model.hpp"

#include "../../core/wginfer_core.hpp"
#include "../../ops/add/op.hpp"
#include "../../ops/linear/op.hpp"
#include "../../utils.hpp"
#ifdef ENABLE_NVIDIA_API
#include "nvidia/vision_ops_nvidia.cuh"
#endif

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace wginfer::models::qwen3_5 {

namespace {

constexpr int32_t kVisionTileBQ = 16;
#ifdef ENABLE_NVIDIA_API
static_assert(kVisionTileBQ == nvidia::kVisionAttnBQ);
#endif

size_t exact_isqrt(size_t n) {
    const size_t r = static_cast<size_t>(std::sqrt(static_cast<double>(n)));
    for (size_t cand = (r > 0 ? r - 1 : 0); cand <= r + 1; ++cand) {
        if (cand * cand == n) {
            return cand;
        }
    }
    return 0;
}

template <typename T>
void vision_add_pos_embed_cpu_impl(
    T *hidden,
    const T *pos_embed_w,
    const int32_t *interp_indices,
    const float *interp_weights,
    size_t num_patches,
    size_t hidden_size) {
    for (size_t p = 0; p < num_patches; ++p) {
        const size_t tap_base = p * 4;
        for (size_t c = 0; c < hidden_size; ++c) {
            float pe = 0.0f;
            for (int k = 0; k < 4; ++k) {
                const size_t row = static_cast<size_t>(interp_indices[tap_base + k]);
                pe += wginfer::utils::cast<float>(pos_embed_w[row * hidden_size + c]) * interp_weights[tap_base + k];
            }
            const float pe_cast = wginfer::utils::cast<float>(wginfer::utils::cast<T>(pe));
            const size_t idx = p * hidden_size + c;
            hidden[idx] = wginfer::utils::cast<T>(wginfer::utils::cast<float>(hidden[idx]) + pe_cast);
        }
    }
}

void vision_add_pos_embed_cpu(
    std::byte *hidden,
    const std::byte *pos_embed_w,
    const int32_t *interp_indices,
    const float *interp_weights,
    wginferDataType_t dtype,
    size_t num_patches,
    size_t hidden_size) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_add_pos_embed_cpu_impl(
            reinterpret_cast<float *>(hidden), reinterpret_cast<const float *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    case WGINFER_DTYPE_F16:
        vision_add_pos_embed_cpu_impl(
            reinterpret_cast<wginfer::fp16_t *>(hidden), reinterpret_cast<const wginfer::fp16_t *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    case WGINFER_DTYPE_BF16:
        vision_add_pos_embed_cpu_impl(
            reinterpret_cast<wginfer::bf16_t *>(hidden), reinterpret_cast<const wginfer::bf16_t *>(pos_embed_w),
            interp_indices, interp_weights, num_patches, hidden_size);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

template <typename T>
void vision_layer_norm_cpu_impl(
    T *out,
    const T *in,
    const T *weight,
    const T *bias,
    size_t rows,
    size_t cols,
    float eps) {
    for (size_t r = 0; r < rows; ++r) {
        const T *in_row = in + r * cols;
        T *out_row = out + r * cols;
        float sum_x = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            sum_x += wginfer::utils::cast<float>(in_row[c]);
        }
        const float mean = sum_x / static_cast<float>(cols);
        float sum_sq = 0.0f;
        for (size_t c = 0; c < cols; ++c) {
            const float dx = wginfer::utils::cast<float>(in_row[c]) - mean;
            sum_sq += dx * dx;
        }
        const float inv_std = 1.0f / std::sqrt(sum_sq / static_cast<float>(cols) + eps);
        for (size_t c = 0; c < cols; ++c) {
            const float dx = wginfer::utils::cast<float>(in_row[c]) - mean;
            const float y = dx * inv_std * wginfer::utils::cast<float>(weight[c]) +
                            (bias != nullptr ? wginfer::utils::cast<float>(bias[c]) : 0.0f);
            out_row[c] = wginfer::utils::cast<T>(y);
        }
    }
}

void vision_layer_norm_cpu(
    std::byte *out,
    const std::byte *in,
    const std::byte *weight,
    const std::byte *bias,
    wginferDataType_t dtype,
    size_t rows,
    size_t cols,
    float eps) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_layer_norm_cpu_impl(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(in),
            reinterpret_cast<const float *>(weight), reinterpret_cast<const float *>(bias),
            rows, cols, eps);
        break;
    case WGINFER_DTYPE_F16:
        vision_layer_norm_cpu_impl(
            reinterpret_cast<wginfer::fp16_t *>(out), reinterpret_cast<const wginfer::fp16_t *>(in),
            reinterpret_cast<const wginfer::fp16_t *>(weight), reinterpret_cast<const wginfer::fp16_t *>(bias),
            rows, cols, eps);
        break;
    case WGINFER_DTYPE_BF16:
        vision_layer_norm_cpu_impl(
            reinterpret_cast<wginfer::bf16_t *>(out), reinterpret_cast<const wginfer::bf16_t *>(in),
            reinterpret_cast<const wginfer::bf16_t *>(weight), reinterpret_cast<const wginfer::bf16_t *>(bias),
            rows, cols, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

template <typename T>
void vision_qkv_rope_cpu_impl(
    T *q_out,
    T *k_out,
    T *v_out,
    const T *qkv_in,
    const float *cos_half,
    const float *sin_half,
    size_t seqlen,
    size_t num_heads,
    size_t head_dim) {
    const size_t half = head_dim / 2;
    const size_t hidden_size = num_heads * head_dim;
    for (size_t s = 0; s < seqlen; ++s) {
        for (size_t h = 0; h < num_heads; ++h) {
            const size_t qkv_base = s * (3 * hidden_size) + h * head_dim;
            const size_t dst_base = (s * num_heads + h) * head_dim;
            for (size_t j = 0; j < half; ++j) {
                const float cosv = cos_half[s * half + j];
                const float sinv = sin_half[s * half + j];

                const float qa = wginfer::utils::cast<float>(qkv_in[qkv_base + j]);
                const float qb = wginfer::utils::cast<float>(qkv_in[qkv_base + j + half]);
                q_out[dst_base + j] = wginfer::utils::cast<T>(qa * cosv - qb * sinv);
                q_out[dst_base + j + half] = wginfer::utils::cast<T>(qb * cosv + qa * sinv);

                const float ka = wginfer::utils::cast<float>(qkv_in[qkv_base + hidden_size + j]);
                const float kb = wginfer::utils::cast<float>(qkv_in[qkv_base + hidden_size + j + half]);
                k_out[dst_base + j] = wginfer::utils::cast<T>(ka * cosv - kb * sinv);
                k_out[dst_base + j + half] = wginfer::utils::cast<T>(kb * cosv + ka * sinv);

                v_out[dst_base + j] = qkv_in[qkv_base + 2 * hidden_size + j];
                v_out[dst_base + j + half] = qkv_in[qkv_base + 2 * hidden_size + j + half];
            }
        }
    }
}

void vision_qkv_rope_cpu(
    std::byte *q_out,
    std::byte *k_out,
    std::byte *v_out,
    const std::byte *qkv_in,
    const float *cos_half,
    const float *sin_half,
    wginferDataType_t dtype,
    size_t seqlen,
    size_t num_heads,
    size_t head_dim) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_qkv_rope_cpu_impl(
            reinterpret_cast<float *>(q_out), reinterpret_cast<float *>(k_out), reinterpret_cast<float *>(v_out),
            reinterpret_cast<const float *>(qkv_in), cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    case WGINFER_DTYPE_F16:
        vision_qkv_rope_cpu_impl(
            reinterpret_cast<wginfer::fp16_t *>(q_out), reinterpret_cast<wginfer::fp16_t *>(k_out),
            reinterpret_cast<wginfer::fp16_t *>(v_out), reinterpret_cast<const wginfer::fp16_t *>(qkv_in),
            cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    case WGINFER_DTYPE_BF16:
        vision_qkv_rope_cpu_impl(
            reinterpret_cast<wginfer::bf16_t *>(q_out), reinterpret_cast<wginfer::bf16_t *>(k_out),
            reinterpret_cast<wginfer::bf16_t *>(v_out), reinterpret_cast<const wginfer::bf16_t *>(qkv_in),
            cos_half, sin_half, seqlen, num_heads, head_dim);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

template <typename T>
void vision_varlen_attention_cpu_impl(
    T *out,
    const T *q,
    const T *k,
    const T *v,
    const std::vector<std::pair<int32_t, int32_t>> &segments,
    size_t num_heads,
    size_t head_dim,
    float scale) {
    std::vector<float> scores;
    std::vector<float> acc(head_dim);
    for (const auto &seg : segments) {
        const size_t seg_start = static_cast<size_t>(seg.first);
        const size_t seg_end = static_cast<size_t>(seg.second);
        const size_t seg_len = seg_end - seg_start;
        scores.resize(seg_len);
        for (size_t h = 0; h < num_heads; ++h) {
            for (size_t qr = seg_start; qr < seg_end; ++qr) {
                const T *q_ptr = q + (qr * num_heads + h) * head_dim;
                float max_score = -std::numeric_limits<float>::infinity();
                for (size_t kj = 0; kj < seg_len; ++kj) {
                    const T *k_ptr = k + ((seg_start + kj) * num_heads + h) * head_dim;
                    float dot = 0.0f;
                    for (size_t d = 0; d < head_dim; ++d) {
                        dot += wginfer::utils::cast<float>(q_ptr[d]) * wginfer::utils::cast<float>(k_ptr[d]);
                    }
                    const float s = dot * scale;
                    scores[kj] = s;
                    max_score = std::max(max_score, s);
                }
                float sum_exp = 0.0f;
                for (size_t kj = 0; kj < seg_len; ++kj) {
                    scores[kj] = std::exp(scores[kj] - max_score);
                    sum_exp += scores[kj];
                }
                std::fill(acc.begin(), acc.end(), 0.0f);
                for (size_t kj = 0; kj < seg_len; ++kj) {
                    const float p = scores[kj] / sum_exp;
                    const T *v_ptr = v + ((seg_start + kj) * num_heads + h) * head_dim;
                    for (size_t d = 0; d < head_dim; ++d) {
                        acc[d] += p * wginfer::utils::cast<float>(v_ptr[d]);
                    }
                }
                T *out_ptr = out + (qr * num_heads + h) * head_dim;
                for (size_t d = 0; d < head_dim; ++d) {
                    out_ptr[d] = wginfer::utils::cast<T>(acc[d]);
                }
            }
        }
    }
}

void vision_varlen_attention_cpu(
    std::byte *out,
    const std::byte *q,
    const std::byte *k,
    const std::byte *v,
    const std::vector<std::pair<int32_t, int32_t>> &segments,
    wginferDataType_t dtype,
    size_t num_heads,
    size_t head_dim,
    float scale) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_varlen_attention_cpu_impl(
            reinterpret_cast<float *>(out), reinterpret_cast<const float *>(q),
            reinterpret_cast<const float *>(k), reinterpret_cast<const float *>(v),
            segments, num_heads, head_dim, scale);
        break;
    case WGINFER_DTYPE_F16:
        vision_varlen_attention_cpu_impl(
            reinterpret_cast<wginfer::fp16_t *>(out), reinterpret_cast<const wginfer::fp16_t *>(q),
            reinterpret_cast<const wginfer::fp16_t *>(k), reinterpret_cast<const wginfer::fp16_t *>(v),
            segments, num_heads, head_dim, scale);
        break;
    case WGINFER_DTYPE_BF16:
        vision_varlen_attention_cpu_impl(
            reinterpret_cast<wginfer::bf16_t *>(out), reinterpret_cast<const wginfer::bf16_t *>(q),
            reinterpret_cast<const wginfer::bf16_t *>(k), reinterpret_cast<const wginfer::bf16_t *>(v),
            segments, num_heads, head_dim, scale);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

template <typename T>
void vision_gelu_cpu_impl(T *data, size_t numel, bool approximate_tanh) {
    constexpr float kSqrt2OverPi = 0.7978845608028654f;
    constexpr float kCoeff = 0.044715f;
    constexpr float kInvSqrt2 = 0.7071067811865475f;
    for (size_t i = 0; i < numel; ++i) {
        const float x = wginfer::utils::cast<float>(data[i]);
        const float y = approximate_tanh
            ? (0.5f * x * (1.0f + std::tanh(kSqrt2OverPi * (x + kCoeff * x * x * x))))
            : (0.5f * x * (1.0f + std::erf(x * kInvSqrt2)));
        data[i] = wginfer::utils::cast<T>(y);
    }
}

void vision_gelu_cpu(std::byte *data, wginferDataType_t dtype, size_t numel, bool approximate_tanh) {
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        vision_gelu_cpu_impl(reinterpret_cast<float *>(data), numel, approximate_tanh);
        break;
    case WGINFER_DTYPE_F16:
        vision_gelu_cpu_impl(reinterpret_cast<wginfer::fp16_t *>(data), numel, approximate_tanh);
        break;
    case WGINFER_DTYPE_BF16:
        vision_gelu_cpu_impl(reinterpret_cast<wginfer::bf16_t *>(data), numel, approximate_tanh);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
}

struct VisionGridPrecomputed {
    std::vector<int32_t> interp_indices;
    std::vector<float> interp_weights;
    std::vector<float> cos_half;
    std::vector<float> sin_half;
    std::vector<std::pair<int32_t, int32_t>> segments;
    std::vector<int32_t> tile_seg_start;
    std::vector<int32_t> tile_seg_end;
    std::vector<int32_t> tile_q_start;
    size_t total_patches = 0;
};

VisionGridPrecomputed precompute_vision_grid(
    const VisionMeta &meta,
    const int64_t *grid_thw,
    size_t num_entries) {
    CHECK_ARGUMENT(grid_thw != nullptr, "Qwen3.5 VisionModel: grid_thw must not be null");
    CHECK_ARGUMENT(num_entries > 0, "Qwen3.5 VisionModel: grid_thw must contain at least one entry");

    const size_t side = exact_isqrt(meta.num_position_embeddings);
    CHECK_ARGUMENT(side > 0, "Qwen3.5 VisionModel: num_position_embeddings must be a positive square");

    const size_t merge = meta.spatial_merge_size;
    CHECK_ARGUMENT(merge > 0, "Qwen3.5 VisionModel: spatial_merge_size must be positive");
    const size_t head_dim = meta.hidden_size / meta.num_heads;
    const size_t half = head_dim / 2;
    const size_t quarter = half / 2;

    std::vector<float> inv_freq(quarter);
    for (size_t k = 0; k < quarter; ++k) {
        inv_freq[k] = 1.0f / std::pow(meta.rope_theta, (2.0f * static_cast<float>(k)) / static_cast<float>(half));
    }

    size_t total_patches = 0;
    for (size_t e = 0; e < num_entries; ++e) {
        const int64_t t = grid_thw[e * 3 + 0];
        const int64_t h = grid_thw[e * 3 + 1];
        const int64_t w = grid_thw[e * 3 + 2];
        CHECK_ARGUMENT(t > 0 && h > 0 && w > 0, "Qwen3.5 VisionModel: grid_thw dimensions must be positive");
        CHECK_ARGUMENT(
            static_cast<size_t>(h) % merge == 0 && static_cast<size_t>(w) % merge == 0,
            "Qwen3.5 VisionModel: spatial dims must be divisible by spatial_merge_size");
        total_patches += static_cast<size_t>(t) * static_cast<size_t>(h) * static_cast<size_t>(w);
    }

    VisionGridPrecomputed out;
    out.total_patches = total_patches;
    out.interp_indices.resize(total_patches * 4);
    out.interp_weights.resize(total_patches * 4);
    out.cos_half.resize(total_patches * half);
    out.sin_half.resize(total_patches * half);

    const float side_minus_1 = static_cast<float>(side - 1);
    const int32_t side_i32 = static_cast<int32_t>(side);
    size_t patch_cursor = 0;

    for (size_t e = 0; e < num_entries; ++e) {
        const size_t t = static_cast<size_t>(grid_thw[e * 3 + 0]);
        const size_t h = static_cast<size_t>(grid_thw[e * 3 + 1]);
        const size_t w = static_cast<size_t>(grid_thw[e * 3 + 2]);
        const size_t hw = h * w;
        const size_t blocks_w = w / merge;
        const float h_denom = static_cast<float>(h > 1 ? h - 1 : 1);
        const float w_denom = static_cast<float>(w > 1 ? w - 1 : 1);

        const size_t frame0_start = patch_cursor;
        for (size_t within = 0; within < hw; ++within) {
            const size_t in_col = within % merge;
            const size_t in_row = (within / merge) % merge;
            const size_t block_col = (within / (merge * merge)) % blocks_w;
            const size_t block_row = within / (merge * merge * blocks_w);
            const size_t row = block_row * merge + in_row;
            const size_t col = block_col * merge + in_col;

            const float src_h = static_cast<float>(row) * side_minus_1 / h_denom;
            const float floor_h = std::floor(src_h);
            const int32_t h0_raw = static_cast<int32_t>(floor_h);
            const int32_t h0 = std::max<int32_t>(0, std::min<int32_t>(side_i32 - 1, h0_raw));
            const int32_t h1 = std::max<int32_t>(0, std::min<int32_t>(side_i32 - 1, h0_raw + 1));
            const float hw1 = std::max(0.0f, 1.0f - std::abs(src_h - floor_h - 1.0f));
            const float hw0 = std::max(0.0f, 1.0f - std::abs(src_h - floor_h));

            const float src_w = static_cast<float>(col) * side_minus_1 / w_denom;
            const float floor_w = std::floor(src_w);
            const int32_t w0_raw = static_cast<int32_t>(floor_w);
            const int32_t w0 = std::max<int32_t>(0, std::min<int32_t>(side_i32 - 1, w0_raw));
            const int32_t w1 = std::max<int32_t>(0, std::min<int32_t>(side_i32 - 1, w0_raw + 1));
            const float ww1 = std::max(0.0f, 1.0f - std::abs(src_w - floor_w - 1.0f));
            const float ww0 = std::max(0.0f, 1.0f - std::abs(src_w - floor_w));

            const size_t tap_base = (frame0_start + within) * 4;
            out.interp_indices[tap_base + 0] = h0 * side_i32 + w0;
            out.interp_indices[tap_base + 1] = h0 * side_i32 + w1;
            out.interp_indices[tap_base + 2] = h1 * side_i32 + w0;
            out.interp_indices[tap_base + 3] = h1 * side_i32 + w1;

            out.interp_weights[tap_base + 0] = hw0 * ww0;
            out.interp_weights[tap_base + 1] = hw0 * ww1;
            out.interp_weights[tap_base + 2] = hw1 * ww0;
            out.interp_weights[tap_base + 3] = hw1 * ww1;

            const size_t rope_base = (frame0_start + within) * half;
            const float row_f = static_cast<float>(row);
            const float col_f = static_cast<float>(col);
            for (size_t k = 0; k < quarter; ++k) {
                const float angle_h = row_f * inv_freq[k];
                out.cos_half[rope_base + k] = std::cos(angle_h);
                out.sin_half[rope_base + k] = std::sin(angle_h);

                const float angle_w = col_f * inv_freq[k];
                out.cos_half[rope_base + quarter + k] = std::cos(angle_w);
                out.sin_half[rope_base + quarter + k] = std::sin(angle_w);
            }
        }

        for (size_t ti = 1; ti < t; ++ti) {
            const size_t frame_start = frame0_start + ti * hw;
            std::copy_n(&out.interp_indices[frame0_start * 4], hw * 4, &out.interp_indices[frame_start * 4]);
            std::copy_n(&out.interp_weights[frame0_start * 4], hw * 4, &out.interp_weights[frame_start * 4]);
            std::copy_n(&out.cos_half[frame0_start * half], hw * half, &out.cos_half[frame_start * half]);
            std::copy_n(&out.sin_half[frame0_start * half], hw * half, &out.sin_half[frame_start * half]);
        }

        for (size_t ti = 0; ti < t; ++ti) {
            const int32_t seg_start = static_cast<int32_t>(patch_cursor);
            const int32_t seg_end = static_cast<int32_t>(patch_cursor + hw);
            out.segments.emplace_back(seg_start, seg_end);
            for (int32_t q_off = seg_start; q_off < seg_end; q_off += kVisionTileBQ) {
                out.tile_seg_start.push_back(seg_start);
                out.tile_seg_end.push_back(seg_end);
                out.tile_q_start.push_back(q_off);
            }
            patch_cursor += hw;
        }
    }

    return out;
}

} // namespace

VisionModel::VisionModel(const VisionMeta &meta, wginferDeviceType_t device_type, int device_id)
    : _meta(meta), _device_type(device_type), _device_id(device_id) {
    CHECK_ARGUMENT(_meta.depth > 0, "Qwen3.5 VisionModel: depth must be positive");
    CHECK_ARGUMENT(_meta.hidden_size > 0 && _meta.num_heads > 0, "Qwen3.5 VisionModel: hidden_size and num_heads must be positive");
    CHECK_ARGUMENT(_meta.hidden_size % _meta.num_heads == 0, "Qwen3.5 VisionModel: hidden_size must be divisible by num_heads");
    const size_t head_dim = _meta.hidden_size / _meta.num_heads;
    CHECK_ARGUMENT(head_dim % 4 == 0 && head_dim <= 128, "Qwen3.5 VisionModel: head_dim must be divisible by 4 and <= 128");
    CHECK_ARGUMENT(exact_isqrt(_meta.num_position_embeddings) > 0, "Qwen3.5 VisionModel: num_position_embeddings must be a square");

    _weights.norm1_w.resize(_meta.depth);
    _weights.norm1_b.resize(_meta.depth);
    _weights.norm2_w.resize(_meta.depth);
    _weights.norm2_b.resize(_meta.depth);
    _weights.attn_qkv_w.resize(_meta.depth);
    _weights.attn_qkv_b.resize(_meta.depth);
    _weights.attn_proj_w.resize(_meta.depth);
    _weights.attn_proj_b.resize(_meta.depth);
    _weights.mlp_fc1_w.resize(_meta.depth);
    _weights.mlp_fc1_b.resize(_meta.depth);
    _weights.mlp_fc2_w.resize(_meta.depth);
    _weights.mlp_fc2_b.resize(_meta.depth);
}

tensor_t VisionModel::scratch(TensorBuffer &buffer, const std::vector<size_t> &shape, wginferDataType_t dtype) const {
    return buffer.get(shape, dtype, _device_type, _device_id);
}

const VisionMeta &VisionModel::meta() const {
    return _meta;
}

wginferDeviceType_t VisionModel::deviceType() const {
    return _device_type;
}

int VisionModel::deviceId() const {
    return _device_id;
}

void VisionModel::setWeight(const std::string &name, tensor_t tensor) {
    CHECK_ARGUMENT(tensor != nullptr, "VisionModel::setWeight: tensor must not be null");
    const size_t patch_in_dim = _meta.in_channels * _meta.temporal_patch_size * _meta.patch_size * _meta.patch_size;
    const size_t merged_dim = _meta.hidden_size * _meta.spatial_merge_size * _meta.spatial_merge_size;

    if (name == "patch_embed_w") {
        if (tensor->ndim() == 5) {
            CHECK_ARGUMENT(
                tensor->shape()[0] == _meta.hidden_size &&
                    tensor->shape()[1] == _meta.in_channels &&
                    tensor->shape()[2] == _meta.temporal_patch_size &&
                    tensor->shape()[3] == _meta.patch_size &&
                    tensor->shape()[4] == _meta.patch_size,
                "Qwen3.5 patch_embed_w 5D shape mismatch");
            ASSERT(tensor->isContiguous(), "Qwen3.5 patch_embed_w must be contiguous");
            tensor = tensor->view({_meta.hidden_size, patch_in_dim});
        } else {
            CHECK_ARGUMENT(
                tensor->ndim() == 2 && tensor->shape()[0] == _meta.hidden_size && tensor->shape()[1] == patch_in_dim,
                "Qwen3.5 patch_embed_w 2D shape mismatch");
        }
        _weights.patch_embed_w = tensor;
        return;
    }
    if (name == "patch_embed_b") {
        CHECK_ARGUMENT(tensor->ndim() == 1 && tensor->shape()[0] == _meta.hidden_size, "Qwen3.5 patch_embed_b shape mismatch");
        _weights.patch_embed_b = tensor;
        return;
    }
    if (name == "pos_embed_w") {
        CHECK_ARGUMENT(
            tensor->ndim() == 2 && tensor->shape()[0] == _meta.num_position_embeddings && tensor->shape()[1] == _meta.hidden_size,
            "Qwen3.5 pos_embed_w shape mismatch");
        _weights.pos_embed_w = tensor;
        return;
    }
    if (name == "merger_norm_w") {
        CHECK_ARGUMENT(tensor->ndim() == 1 && tensor->shape()[0] == _meta.hidden_size, "Qwen3.5 merger_norm_w shape mismatch");
        _weights.merger_norm_w = tensor;
        return;
    }
    if (name == "merger_norm_b") {
        CHECK_ARGUMENT(tensor->ndim() == 1 && tensor->shape()[0] == _meta.hidden_size, "Qwen3.5 merger_norm_b shape mismatch");
        _weights.merger_norm_b = tensor;
        return;
    }
    if (name == "merger_fc1_w") {
        CHECK_ARGUMENT(
            tensor->ndim() == 2 && tensor->shape()[0] == merged_dim && tensor->shape()[1] == merged_dim,
            "Qwen3.5 merger_fc1_w shape mismatch");
        _weights.merger_fc1_w = tensor;
        return;
    }
    if (name == "merger_fc1_b") {
        CHECK_ARGUMENT(tensor->ndim() == 1 && tensor->shape()[0] == merged_dim, "Qwen3.5 merger_fc1_b shape mismatch");
        _weights.merger_fc1_b = tensor;
        return;
    }
    if (name == "merger_fc2_w") {
        CHECK_ARGUMENT(
            tensor->ndim() == 2 && tensor->shape()[0] == _meta.out_hidden_size && tensor->shape()[1] == merged_dim,
            "Qwen3.5 merger_fc2_w shape mismatch");
        _weights.merger_fc2_w = tensor;
        return;
    }
    if (name == "merger_fc2_b") {
        CHECK_ARGUMENT(tensor->ndim() == 1 && tensor->shape()[0] == _meta.out_hidden_size, "Qwen3.5 merger_fc2_b shape mismatch");
        _weights.merger_fc2_b = tensor;
        return;
    }
    throw std::invalid_argument("Unknown global Qwen3.5 vision weight: " + name);
}

void VisionModel::setBlockWeight(const std::string &name, size_t block_idx, tensor_t tensor) {
    CHECK_ARGUMENT(block_idx < _meta.depth, "Qwen3.5 vision block_idx out of range");
    CHECK_ARGUMENT(tensor != nullptr, "VisionModel::setBlockWeight: tensor must not be null");

    if (name == "norm1_w") {
        _weights.norm1_w.at(block_idx) = tensor;
    } else if (name == "norm1_b") {
        _weights.norm1_b.at(block_idx) = tensor;
    } else if (name == "norm2_w") {
        _weights.norm2_w.at(block_idx) = tensor;
    } else if (name == "norm2_b") {
        _weights.norm2_b.at(block_idx) = tensor;
    } else if (name == "attn_qkv_w") {
        _weights.attn_qkv_w.at(block_idx) = tensor;
    } else if (name == "attn_qkv_b") {
        _weights.attn_qkv_b.at(block_idx) = tensor;
    } else if (name == "attn_proj_w") {
        _weights.attn_proj_w.at(block_idx) = tensor;
    } else if (name == "attn_proj_b") {
        _weights.attn_proj_b.at(block_idx) = tensor;
    } else if (name == "mlp_fc1_w") {
        _weights.mlp_fc1_w.at(block_idx) = tensor;
    } else if (name == "mlp_fc1_b") {
        _weights.mlp_fc1_b.at(block_idx) = tensor;
    } else if (name == "mlp_fc2_w") {
        _weights.mlp_fc2_w.at(block_idx) = tensor;
    } else if (name == "mlp_fc2_b") {
        _weights.mlp_fc2_b.at(block_idx) = tensor;
    } else {
        throw std::invalid_argument("Unknown per-block Qwen3.5 vision weight: " + name);
    }
}

tensor_t VisionModel::forward(tensor_t pixel_values, const int64_t *grid_thw, size_t num_entries) {
    CHECK_ARGUMENT(pixel_values != nullptr, "Qwen3.5 VisionModel::forward: pixel_values must not be null");
    CHECK_ARGUMENT(pixel_values->ndim() == 2, "Qwen3.5 VisionModel::forward: pixel_values must be 2D");
    CHECK_ARGUMENT(pixel_values->dtype() == _meta.dtype, "Qwen3.5 VisionModel::forward: pixel_values dtype mismatch");
    CHECK_ARGUMENT(
        pixel_values->deviceType() == _device_type && pixel_values->deviceId() == _device_id,
        "Qwen3.5 VisionModel::forward: pixel_values device mismatch");
    CHECK_ARGUMENT(pixel_values->isContiguous(), "Qwen3.5 VisionModel::forward: pixel_values must be contiguous");

    const size_t patch_in_dim = _meta.in_channels * _meta.temporal_patch_size * _meta.patch_size * _meta.patch_size;
    CHECK_ARGUMENT(pixel_values->shape()[1] == patch_in_dim, "Qwen3.5 VisionModel::forward: pixel_values patch dim mismatch");

    ASSERT(_weights.patch_embed_w != nullptr && _weights.pos_embed_w != nullptr &&
               _weights.merger_norm_w != nullptr && _weights.merger_fc1_w != nullptr && _weights.merger_fc2_w != nullptr,
           "Qwen3.5 VisionModel::forward: missing global vision weights");

    const VisionGridPrecomputed grid = precompute_vision_grid(_meta, grid_thw, num_entries);
    const size_t num_patches = grid.total_patches;
    CHECK_ARGUMENT(pixel_values->shape()[0] == num_patches, "Qwen3.5 VisionModel::forward: pixel_values rows != sum(grid_thw)");

    const size_t merge_unit = _meta.spatial_merge_size * _meta.spatial_merge_size;
    CHECK_ARGUMENT(num_patches % merge_unit == 0, "Qwen3.5 VisionModel::forward: num_patches must be divisible by merge_unit");
    const size_t merged_tokens = num_patches / merge_unit;
    const size_t merged_dim = _meta.hidden_size * merge_unit;
    const size_t head_dim = _meta.hidden_size / _meta.num_heads;
    const size_t half = head_dim / 2;
    const float attn_scale = std::pow(static_cast<float>(head_dim), -0.5f);

    wginfer::core::context().setDevice(_device_type, _device_id);

    tensor_t hidden = scratch(_buf_hidden, {num_patches, _meta.hidden_size}, _meta.dtype);
    ops::linear(hidden, pixel_values, _weights.patch_embed_w, _weights.patch_embed_b);

#ifdef ENABLE_NVIDIA_API
    tensor_t dev_interp_idx, dev_interp_w, dev_cos, dev_sin, dev_seg_start, dev_seg_end, dev_q_start;
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        dev_interp_idx = scratch(_buf_interp_indices, {num_patches, 4}, WGINFER_DTYPE_I32);
        dev_interp_w = scratch(_buf_interp_weights, {num_patches, 4}, WGINFER_DTYPE_F32);
        dev_cos = scratch(_buf_cos_half, {num_patches, half}, WGINFER_DTYPE_F32);
        dev_sin = scratch(_buf_sin_half, {num_patches, half}, WGINFER_DTYPE_F32);
        dev_seg_start = scratch(_buf_tile_seg_start, {grid.tile_seg_start.size()}, WGINFER_DTYPE_I32);
        dev_seg_end = scratch(_buf_tile_seg_end, {grid.tile_seg_end.size()}, WGINFER_DTYPE_I32);
        dev_q_start = scratch(_buf_tile_q_start, {grid.tile_q_start.size()}, WGINFER_DTYPE_I32);

        dev_interp_idx->load(grid.interp_indices.data());
        dev_interp_w->load(grid.interp_weights.data());
        dev_cos->load(grid.cos_half.data());
        dev_sin->load(grid.sin_half.data());
        dev_seg_start->load(grid.tile_seg_start.data());
        dev_seg_end->load(grid.tile_seg_end.data());
        dev_q_start->load(grid.tile_q_start.data());

        nvidia::vision_add_pos_embed(
            hidden->data(),
            _weights.pos_embed_w->data(),
            reinterpret_cast<const int32_t *>(dev_interp_idx->data()),
            reinterpret_cast<const float *>(dev_interp_w->data()),
            _meta.dtype,
            num_patches,
            _meta.hidden_size);
    } else
#endif
    {
        vision_add_pos_embed_cpu(
            hidden->data(),
            _weights.pos_embed_w->data(),
            grid.interp_indices.data(),
            grid.interp_weights.data(),
            _meta.dtype,
            num_patches,
            _meta.hidden_size);
    }

    tensor_t norm_out = scratch(_buf_norm, {num_patches, _meta.hidden_size}, _meta.dtype);
    tensor_t qkv = scratch(_buf_qkv, {num_patches, 3 * _meta.hidden_size}, _meta.dtype);
    tensor_t q = scratch(_buf_q, {num_patches, _meta.num_heads, head_dim}, _meta.dtype);
    tensor_t k = scratch(_buf_k, {num_patches, _meta.num_heads, head_dim}, _meta.dtype);
    tensor_t v = scratch(_buf_v, {num_patches, _meta.num_heads, head_dim}, _meta.dtype);
    tensor_t attn_out = scratch(_buf_attn_out, {num_patches, _meta.num_heads, head_dim}, _meta.dtype);
    tensor_t attn_out_2d = attn_out->view({num_patches, _meta.hidden_size});
    tensor_t proj_out = scratch(_buf_proj, {num_patches, _meta.hidden_size}, _meta.dtype);
    tensor_t mlp_mid = scratch(_buf_mlp_mid, {num_patches, _meta.intermediate_size}, _meta.dtype);

    for (size_t b = 0; b < _meta.depth; ++b) {
        ASSERT(_weights.norm1_w[b] != nullptr && _weights.norm2_w[b] != nullptr &&
                   _weights.attn_qkv_w[b] != nullptr && _weights.attn_proj_w[b] != nullptr &&
                   _weights.mlp_fc1_w[b] != nullptr && _weights.mlp_fc2_w[b] != nullptr,
               "Qwen3.5 VisionModel::forward: missing block weights");

#ifdef ENABLE_NVIDIA_API
        if (_device_type == WGINFER_DEVICE_NVIDIA) {
            nvidia::vision_layer_norm(
                norm_out->data(),
                hidden->data(),
                _weights.norm1_w[b]->data(),
                _weights.norm1_b[b] ? _weights.norm1_b[b]->data() : nullptr,
                _meta.dtype,
                num_patches,
                _meta.hidden_size,
                _meta.layer_norm_eps);
            ops::linear(qkv, norm_out, _weights.attn_qkv_w[b], _weights.attn_qkv_b[b]);
            nvidia::vision_qkv_rope(
                q->data(),
                k->data(),
                v->data(),
                qkv->data(),
                reinterpret_cast<const float *>(dev_cos->data()),
                reinterpret_cast<const float *>(dev_sin->data()),
                _meta.dtype,
                num_patches,
                _meta.num_heads,
                head_dim);
            nvidia::vision_varlen_attention(
                attn_out->data(),
                q->data(),
                k->data(),
                v->data(),
                reinterpret_cast<const int32_t *>(dev_seg_start->data()),
                reinterpret_cast<const int32_t *>(dev_seg_end->data()),
                reinterpret_cast<const int32_t *>(dev_q_start->data()),
                grid.tile_seg_start.size(),
                _meta.dtype,
                _meta.num_heads,
                head_dim,
                attn_scale);
        } else
#endif
        {
            vision_layer_norm_cpu(
                norm_out->data(),
                hidden->data(),
                _weights.norm1_w[b]->data(),
                _weights.norm1_b[b] ? _weights.norm1_b[b]->data() : nullptr,
                _meta.dtype,
                num_patches,
                _meta.hidden_size,
                _meta.layer_norm_eps);
            ops::linear(qkv, norm_out, _weights.attn_qkv_w[b], _weights.attn_qkv_b[b]);
            vision_qkv_rope_cpu(
                q->data(),
                k->data(),
                v->data(),
                qkv->data(),
                grid.cos_half.data(),
                grid.sin_half.data(),
                _meta.dtype,
                num_patches,
                _meta.num_heads,
                head_dim);
            vision_varlen_attention_cpu(
                attn_out->data(),
                q->data(),
                k->data(),
                v->data(),
                grid.segments,
                _meta.dtype,
                _meta.num_heads,
                head_dim,
                attn_scale);
        }

        ops::linear(proj_out, attn_out_2d, _weights.attn_proj_w[b], _weights.attn_proj_b[b]);
        ops::add(hidden, hidden, proj_out);

#ifdef ENABLE_NVIDIA_API
        if (_device_type == WGINFER_DEVICE_NVIDIA) {
            nvidia::vision_layer_norm(
                norm_out->data(),
                hidden->data(),
                _weights.norm2_w[b]->data(),
                _weights.norm2_b[b] ? _weights.norm2_b[b]->data() : nullptr,
                _meta.dtype,
                num_patches,
                _meta.hidden_size,
                _meta.layer_norm_eps);
            ops::linear(mlp_mid, norm_out, _weights.mlp_fc1_w[b], _weights.mlp_fc1_b[b]);
            nvidia::vision_gelu(mlp_mid->data(), _meta.dtype, mlp_mid->numel(), true);
        } else
#endif
        {
            vision_layer_norm_cpu(
                norm_out->data(),
                hidden->data(),
                _weights.norm2_w[b]->data(),
                _weights.norm2_b[b] ? _weights.norm2_b[b]->data() : nullptr,
                _meta.dtype,
                num_patches,
                _meta.hidden_size,
                _meta.layer_norm_eps);
            ops::linear(mlp_mid, norm_out, _weights.mlp_fc1_w[b], _weights.mlp_fc1_b[b]);
            vision_gelu_cpu(mlp_mid->data(), _meta.dtype, mlp_mid->numel(), true);
        }

        ops::linear(proj_out, mlp_mid, _weights.mlp_fc2_w[b], _weights.mlp_fc2_b[b]);
        ops::add(hidden, hidden, proj_out);
    }

#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        nvidia::vision_layer_norm(
            norm_out->data(),
            hidden->data(),
            _weights.merger_norm_w->data(),
            _weights.merger_norm_b ? _weights.merger_norm_b->data() : nullptr,
            _meta.dtype,
            num_patches,
            _meta.hidden_size,
            _meta.layer_norm_eps);
    } else
#endif
    {
        vision_layer_norm_cpu(
            norm_out->data(),
            hidden->data(),
            _weights.merger_norm_w->data(),
            _weights.merger_norm_b ? _weights.merger_norm_b->data() : nullptr,
            _meta.dtype,
            num_patches,
            _meta.hidden_size,
            _meta.layer_norm_eps);
    }

    tensor_t merged_in = norm_out->view({merged_tokens, merged_dim});
    tensor_t merger_fc1_out = scratch(_buf_merger_fc1, {merged_tokens, merged_dim}, _meta.dtype);
    ops::linear(merger_fc1_out, merged_in, _weights.merger_fc1_w, _weights.merger_fc1_b);
#ifdef ENABLE_NVIDIA_API
    if (_device_type == WGINFER_DEVICE_NVIDIA) {
        nvidia::vision_gelu(merger_fc1_out->data(), _meta.dtype, merger_fc1_out->numel(), false);
    } else
#endif
    {
        vision_gelu_cpu(merger_fc1_out->data(), _meta.dtype, merger_fc1_out->numel(), false);
    }

    tensor_t out = Tensor::create({merged_tokens, _meta.out_hidden_size}, _meta.dtype, _device_type, _device_id);
    ops::linear(out, merger_fc1_out, _weights.merger_fc2_w, _weights.merger_fc2_b);
    return out;
}

} // namespace wginfer::models::qwen3_5
