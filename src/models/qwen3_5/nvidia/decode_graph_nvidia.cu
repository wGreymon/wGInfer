#include "../decode_graph.hpp"
#include "../model.hpp"
#include "qwen3_5_ops_nvidia.cuh"

#include "../../../core/context/context.hpp"
#include "../../../device/scoped_device.hpp"
#include "../../../ops/argmax/nvidia/argmax_nvidia.cuh"
#include "../../../ops/gated_rms_norm/nvidia/gated_rms_norm_nvidia.cuh"
#include "../../../ops/linear/op.hpp"
#include "../../../ops/linear_attention/nvidia/linear_attention_nvidia.cuh"
#include "../../../ops/rms_norm/nvidia/rms_norm_nvidia.cuh"
#include "../../../ops/self_attention/nvidia/self_attention_nvidia.cuh"
#include "../../../ops/swiglu/nvidia/swiglu_nvidia.cuh"
#include "../../../utils/gpu_utils.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

namespace wginfer::models::qwen3_5 {

namespace {

constexpr size_t kMaxDecodeSplits = 128;

struct DecodeStepMeta {
    int64_t token_id;
    size_t start_pos;
    size_t total_len;
};

__device__ __forceinline__ float block_reduce_sum_256(float sum_sq, float *s_warp) {
    constexpr int kWarps = 256 / 32;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_sq += __shfl_xor_sync(0xffffffff, sum_sq, off);
    }
    if (lane == 0) {
        s_warp[warp] = sum_sq;
    }
    __syncthreads();

    float total_sq = (lane < kWarps) ? s_warp[lane] : 0.0f;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        total_sq += __shfl_xor_sync(0xffffffff, total_sq, off);
    }
    return total_sq;
}

template <typename T>
__global__ void decode_entry_embed_rms_norm_kernel(
    DecodeStepMeta *meta_dst,
    const DecodeStepMeta *meta_src,
    T *__restrict__ x_out,
    T *__restrict__ x_norm_out,
    const T *__restrict__ in_embed,
    const T *__restrict__ norm_w,
    size_t hs,
    float eps) {
    static_assert(sizeof(DecodeStepMeta) == 3 * sizeof(uint64_t));
    constexpr int kBlock = 256;
    constexpr int kWarps = kBlock / 32;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ int64_t s_token_id;
    __shared__ float s_warp[kWarps];

    if (meta_src != nullptr) {
        if (tid < 3) {
            reinterpret_cast<uint64_t *>(meta_dst)[tid] =
                reinterpret_cast<const uint64_t *>(meta_src)[tid];
        }
        if (tid == 0) {
            s_token_id = meta_src->token_id;
        }
    } else {
        if (tid == 0) {
            s_token_id = meta_dst->token_id;
        }
    }
    __syncthreads();

    const size_t row_off = static_cast<size_t>(s_token_id) * hs;
    const T *emb_row = in_embed + row_off;

    constexpr int kVec = static_cast<int>(sizeof(uint4) / sizeof(T));
    const uintptr_t ptr_bits =
        reinterpret_cast<uintptr_t>(emb_row) |
        reinterpret_cast<uintptr_t>(x_out) |
        reinterpret_cast<uintptr_t>(x_norm_out) |
        reinterpret_cast<uintptr_t>(norm_w);
    const bool use_vec = ((ptr_bits & 0xFULL) == 0) && ((hs % kVec) == 0);

    float sum_sq = 0.0f;
    if (use_vec) {
        const size_t num_packs = hs / kVec;
        const auto *emb_packs = reinterpret_cast<const uint4 *>(emb_row);
        const auto *w_packs = reinterpret_cast<const uint4 *>(norm_w);
        auto *x_packs = reinterpret_cast<uint4 *>(x_out);
        auto *norm_packs = reinterpret_cast<uint4 *>(x_norm_out);

        if (num_packs <= kBlock) {
            float vals[kVec] = {};
            if (static_cast<size_t>(tid) < num_packs) {
                const uint4 e_u4 = emb_packs[tid];
                x_packs[tid] = e_u4;
                const T *e_elems = reinterpret_cast<const T *>(&e_u4);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const float v = to_float(e_elems[j]);
                    vals[j] = v;
                    sum_sq += v * v;
                }
            }
            const float total_sq = block_reduce_sum_256(sum_sq, s_warp);
            const float inv_rms = rsqrtf(total_sq / static_cast<float>(hs) + eps);

            if (static_cast<size_t>(tid) < num_packs) {
                const uint4 w_u4 = w_packs[tid];
                const T *w_elems = reinterpret_cast<const T *>(&w_u4);
                uint4 out_u4;
                T *out_elems = reinterpret_cast<T *>(&out_u4);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    out_elems[j] = from_float<T>(vals[j] * to_float(w_elems[j]) * inv_rms);
                }
                norm_packs[tid] = out_u4;
            }
        } else {
            for (size_t p = tid; p < num_packs; p += kBlock) {
                const uint4 e_u4 = emb_packs[p];
                x_packs[p] = e_u4;
                const T *e_elems = reinterpret_cast<const T *>(&e_u4);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    const float v = to_float(e_elems[j]);
                    sum_sq += v * v;
                }
            }
            const float total_sq = block_reduce_sum_256(sum_sq, s_warp);
            const float inv_rms = rsqrtf(total_sq / static_cast<float>(hs) + eps);

            for (size_t p = tid; p < num_packs; p += kBlock) {
                const uint4 e_u4 = emb_packs[p];
                const uint4 w_u4 = w_packs[p];
                const T *e_elems = reinterpret_cast<const T *>(&e_u4);
                const T *w_elems = reinterpret_cast<const T *>(&w_u4);
                uint4 out_u4;
                T *out_elems = reinterpret_cast<T *>(&out_u4);
#pragma unroll
                for (int j = 0; j < kVec; ++j) {
                    out_elems[j] = from_float<T>(to_float(e_elems[j]) * to_float(w_elems[j]) * inv_rms);
                }
                norm_packs[p] = out_u4;
            }
        }
    } else {
        for (size_t c = tid; c < hs; c += kBlock) {
            const T val_t = emb_row[c];
            x_out[c] = val_t;
            const float v = to_float(val_t);
            sum_sq += v * v;
        }
        const float total_sq = block_reduce_sum_256(sum_sq, s_warp);
        const float inv_rms = rsqrtf(total_sq / static_cast<float>(hs) + eps);

        for (size_t c = tid; c < hs; c += kBlock) {
            const float v = to_float(emb_row[c]);
            const float w = to_float(norm_w[c]);
            x_norm_out[c] = from_float<T>(v * w * inv_rms);
        }
    }
}

void launch_decode_entry_embed_rms_norm(
    DecodeStepMeta *meta_dst,
    const DecodeStepMeta *meta_src,
    std::byte *x_out,
    std::byte *x_norm_out,
    const std::byte *in_embed,
    const std::byte *norm_w,
    wginferDataType_t dtype,
    size_t hs,
    float eps,
    cudaStream_t stream) {
    constexpr int kBlock = 256;
    switch (dtype) {
    case WGINFER_DTYPE_F32:
        decode_entry_embed_rms_norm_kernel<float><<<1, kBlock, 0, stream>>>(
            meta_dst, meta_src, reinterpret_cast<float *>(x_out), reinterpret_cast<float *>(x_norm_out),
            reinterpret_cast<const float *>(in_embed), reinterpret_cast<const float *>(norm_w), hs, eps);
        break;
    case WGINFER_DTYPE_F16:
        decode_entry_embed_rms_norm_kernel<half><<<1, kBlock, 0, stream>>>(
            meta_dst, meta_src, reinterpret_cast<half *>(x_out), reinterpret_cast<half *>(x_norm_out),
            reinterpret_cast<const half *>(in_embed), reinterpret_cast<const half *>(norm_w), hs, eps);
        break;
    case WGINFER_DTYPE_BF16:
        decode_entry_embed_rms_norm_kernel<__nv_bfloat16><<<1, kBlock, 0, stream>>>(
            meta_dst, meta_src, reinterpret_cast<__nv_bfloat16 *>(x_out),
            reinterpret_cast<__nv_bfloat16 *>(x_norm_out), reinterpret_cast<const __nv_bfloat16 *>(in_embed),
            reinterpret_cast<const __nv_bfloat16 *>(norm_w), hs, eps);
        break;
    default:
        EXCEPTION_UNSUPPORTED_DATATYPE(dtype);
    }
    CUDA_CHECK(cudaGetLastError());
}

class CaptureGuard {
public:
    explicit CaptureGuard(cudaStream_t stream) : _stream(stream), _active(true) {}
    CaptureGuard(const CaptureGuard &) = delete;
    CaptureGuard &operator=(const CaptureGuard &) = delete;

    void disarm() { _active = false; }

    ~CaptureGuard() {
        if (_active) {
            cudaGraph_t discarded = nullptr;
            cudaStreamEndCapture(_stream, &discarded);
            if (discarded) {
                cudaGraphDestroy(discarded);
            }
        }
    }

private:
    cudaStream_t _stream;
    bool _active;
};

bool valid_tensor_1d(const Tensor *t, int device_id, wginferDataType_t dtype, size_t d0) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 1 && t->shape()[0] == d0;
}

bool valid_tensor_1d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0) {
    return valid_tensor_1d(t.get(), device_id, dtype, d0);
}

bool valid_tensor_1d_param(const tensor_t &t, int device_id, size_t d0) {
    if (!t || t->deviceType() != WGINFER_DEVICE_NVIDIA || t->deviceId() != device_id ||
        !t->isContiguous() || t->ndim() != 1 || t->shape()[0] != d0) {
        return false;
    }
    const auto dt = t->dtype();
    return dt == WGINFER_DTYPE_F32 || dt == WGINFER_DTYPE_F16 || dt == WGINFER_DTYPE_BF16;
}

bool valid_tensor_2d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 2 &&
           t->shape()[0] == d0 && t->shape()[1] == d1;
}

bool valid_tensor_3d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1, size_t d2) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 3 &&
           t->shape()[0] == d0 && t->shape()[1] == d1 && t->shape()[2] == d2;
}

bool valid_kv_cache_3d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t min_rows, size_t nkvh, size_t dh) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 3 &&
           t->shape()[0] >= min_rows && t->shape()[1] == nkvh && t->shape()[2] == dh;
}

template <typename T>
uint64_t float_bits(T v);

template <>
uint64_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return static_cast<uint64_t>(bits);
}

class NvidiaDecodeGraph final : public DecodeGraph {
public:
    explicit NvidiaDecodeGraph(int device_id) : _device_id(device_id) {}

    ~NvidiaDecodeGraph() override {
        release_all();
    }

    void invalidate() override {
        reset_graph();
    }

    std::optional<int64_t> try_infer_greedy(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        const ModelWeights &weights,
        const std::vector<tensor_t> &full_k_cache,
        const std::vector<tensor_t> &full_v_cache,
        const std::vector<tensor_t> &linear_recurrent_state,
        const std::vector<tensor_t> &linear_qkv_history_gpu,
        int64_t token_id,
        size_t start_pos,
        bool &need_sync_from_default) override {
        const char *disable = std::getenv("WGINFER_DISABLE_CUDA_GRAPH");
        if (disable && std::strcmp(disable, "1") == 0) {
            return std::nullopt;
        }

        wginfer::core::context().setDevice(WGINFER_DEVICE_NVIDIA, _device_id);
        const auto *api = wginfer::core::context().runtime().api();
        device::ScopedDevice device_scope(api, _device_id);

        const size_t total_len = start_pos + 1;
        bool has_linear = false;
        bool has_full = false;
        std::vector<tensor_t> packed_mlp_weights;
        std::vector<tensor_t> packed_full_weights;
        std::vector<tensor_t> packed_lin_weights;

        const bool fast_replay =
            _exec && matches_captured_signature(meta, layer_types, weights, full_k_cache, full_v_cache,
                                                linear_recurrent_state, linear_qkv_history_gpu, total_len);
        if (!fast_replay) {
            std::vector<uintptr_t> signature;
            if (!validate_and_build_signature(
                    meta, layer_types, weights, full_k_cache, full_v_cache,
                    linear_recurrent_state, linear_qkv_history_gpu, total_len,
                    has_linear, has_full, packed_mlp_weights, packed_full_weights, packed_lin_weights,
                    signature)) {
                reset_graph();
                return std::nullopt;
            }
            if (!_buffers_ready) {
                allocate_resources(meta, has_linear, has_full);
            } else if (signature != _captured_sig) {
                reset_graph();
                ensure_mode_buffers(meta, has_linear, has_full);
            }
            _captured_sig = std::move(signature);
        }

        if (need_sync_from_default) {
            CUDA_CHECK(cudaEventRecord(_sync_event, nullptr));
            CUDA_CHECK(cudaStreamWaitEvent(_stream, _sync_event, 0));
            need_sync_from_default = false;
        }

        _h_meta->token_id = token_id;
        _h_meta->start_pos = start_pos;
        _h_meta->total_len = total_len;
        std::atomic_thread_fence(std::memory_order_release);

        const auto wginfer_stream = reinterpret_cast<wginferStream_t>(_stream);
        auto launch_step = [&]() {
            const DecodeStepMeta *mapped_meta = _use_mapped_host ? _h_meta_dev : nullptr;
            if (!_use_mapped_host) {
                CUDA_CHECK(cudaMemcpyAsync(_d_meta->data(), _h_meta, sizeof(DecodeStepMeta),
                                           cudaMemcpyHostToDevice, _stream));
            }
            enqueue_decode_ops(
                meta, layer_types, weights, full_k_cache, full_v_cache,
                linear_recurrent_state, linear_qkv_history_gpu,
                packed_mlp_weights, packed_full_weights, packed_lin_weights, mapped_meta, wginfer_stream);
            if (!_use_mapped_host) {
                CUDA_CHECK(cudaMemcpyAsync(_h_token, _d_max_idx->data(), sizeof(int64_t),
                                           cudaMemcpyDeviceToHost, _stream));
            }
        };

        if (!_warmed_up) {
            launch_step();
            _warmed_up = true;
        } else if (!_exec) {
            CUDA_CHECK(cudaStreamBeginCapture(_stream, cudaStreamCaptureModeThreadLocal));
            CaptureGuard guard(_stream);
            launch_step();
            cudaGraph_t graph = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(_stream, &graph));
            guard.disarm();
            CUDA_CHECK(cudaGraphInstantiateWithFlags(&_exec, graph, 0));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaGraphLaunch(_exec, _stream));
        } else {
            CUDA_CHECK(cudaGraphLaunch(_exec, _stream));
        }

        CUDA_CHECK(cudaStreamSynchronize(_stream));
        std::atomic_thread_fence(std::memory_order_acquire);
        return *_h_token;
    }

private:
    static constexpr size_t kHeaderFields = 19;
    static constexpr size_t kLayerFields = 18;

    bool valid_meta_basic(const ModelMeta &meta, const std::vector<LayerType> &layer_types) const {
        if (meta.nlayer == 0 || meta.hs == 0 || meta.di == 0 || meta.voc == 0 ||
            meta.epsilon < 0.0f || layer_types.size() != meta.nlayer) {
            return false;
        }
        return meta.dtype == WGINFER_DTYPE_F32 || meta.dtype == WGINFER_DTYPE_F16 ||
               meta.dtype == WGINFER_DTYPE_BF16;
    }

    bool matches_captured_signature(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        const ModelWeights &weights,
        const std::vector<tensor_t> &full_k_cache,
        const std::vector<tensor_t> &full_v_cache,
        const std::vector<tensor_t> &linear_recurrent_state,
        const std::vector<tensor_t> &linear_qkv_history_gpu,
        size_t total_len) const {
        if (!valid_meta_basic(meta, layer_types) ||
            _captured_sig.size() != kHeaderFields + meta.nlayer * kLayerFields) {
            return false;
        }
        if (full_k_cache.size() != meta.nlayer || full_v_cache.size() != meta.nlayer ||
            linear_recurrent_state.size() != meta.nlayer || linear_qkv_history_gpu.size() != meta.nlayer) {
            return false;
        }

        const tensor_t &out_embed = weights.out_embed ? weights.out_embed : weights.in_embed;
        size_t idx = 0;
        auto match = [&](uintptr_t v) -> bool { return _captured_sig[idx++] == v; };
        if (!match(static_cast<uintptr_t>(meta.nlayer)) ||
            !match(static_cast<uintptr_t>(meta.hs)) ||
            !match(static_cast<uintptr_t>(meta.nh)) ||
            !match(static_cast<uintptr_t>(meta.nkvh)) ||
            !match(static_cast<uintptr_t>(meta.dh)) ||
            !match(static_cast<uintptr_t>(meta.di)) ||
            !match(static_cast<uintptr_t>(meta.voc)) ||
            !match(static_cast<uintptr_t>(meta.dtype)) ||
            !match(static_cast<uintptr_t>(float_bits(meta.epsilon))) ||
            !match(static_cast<uintptr_t>(float_bits(meta.theta))) ||
            !match(static_cast<uintptr_t>(meta.linear_num_key_heads)) ||
            !match(static_cast<uintptr_t>(meta.linear_num_value_heads)) ||
            !match(static_cast<uintptr_t>(meta.linear_key_head_dim)) ||
            !match(static_cast<uintptr_t>(meta.linear_value_head_dim)) ||
            !match(static_cast<uintptr_t>(meta.linear_conv_kernel_dim)) ||
            !match(static_cast<uintptr_t>(float_bits(meta.partial_rotary_factor))) ||
            !valid_tensor_2d(weights.in_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(weights.in_embed->data())) ||
            !valid_tensor_2d(out_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(out_embed->data())) ||
            !valid_tensor_1d(weights.out_norm_w, _device_id, meta.dtype, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(weights.out_norm_w->data()))) {
            return false;
        }

        const size_t key_dim = meta.linear_num_key_heads * meta.linear_key_head_dim;
        const size_t val_dim = meta.linear_num_value_heads * meta.linear_value_head_dim;
        const size_t qkv_dim = 2 * key_dim + val_dim;
        const size_t q_dim = meta.nh * meta.dh * 2;
        const size_t kv_dim = meta.nkvh * meta.dh;
        const size_t o_in = meta.nh * meta.dh;

        for (size_t l = 0; l < meta.nlayer; ++l) {
            if (!match(static_cast<uintptr_t>(layer_types[l])) ||
                !valid_tensor_1d(weights.attn_norm_w[l], _device_id, meta.dtype, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(weights.attn_norm_w[l]->data())) ||
                !valid_tensor_1d(weights.mlp_norm_w[l], _device_id, meta.dtype, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(weights.mlp_norm_w[l]->data())) ||
                !valid_tensor_2d(weights.mlp_gate_w[l], _device_id, meta.dtype, meta.di, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(weights.mlp_gate_w[l]->data())) ||
                !valid_tensor_2d(weights.mlp_up_w[l], _device_id, meta.dtype, meta.di, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(weights.mlp_up_w[l]->data())) ||
                !valid_tensor_2d(weights.mlp_down_w[l], _device_id, meta.dtype, meta.hs, meta.di) ||
                !match(reinterpret_cast<uintptr_t>(weights.mlp_down_w[l]->data()))) {
                return false;
            }

            if (layer_types[l] == LayerType::FullAttention) {
                if (!valid_tensor_2d(weights.full_attn_q_w[l], _device_id, meta.dtype, q_dim, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_q_w[l]->data())) ||
                    !valid_tensor_2d(weights.full_attn_k_w[l], _device_id, meta.dtype, kv_dim, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_k_w[l]->data())) ||
                    !valid_tensor_2d(weights.full_attn_v_w[l], _device_id, meta.dtype, kv_dim, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_v_w[l]->data())) ||
                    !valid_tensor_2d(weights.full_attn_o_w[l], _device_id, meta.dtype, meta.hs, o_in) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_o_w[l]->data())) ||
                    !valid_tensor_1d(weights.full_attn_q_norm_w[l], _device_id, meta.dtype, meta.dh) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_q_norm_w[l]->data())) ||
                    !valid_tensor_1d(weights.full_attn_k_norm_w[l], _device_id, meta.dtype, meta.dh) ||
                    !match(reinterpret_cast<uintptr_t>(weights.full_attn_k_norm_w[l]->data())) ||
                    !valid_kv_cache_3d(full_k_cache[l], _device_id, meta.dtype, total_len, meta.nkvh, meta.dh) ||
                    !match(reinterpret_cast<uintptr_t>(full_k_cache[l]->data())) ||
                    !valid_kv_cache_3d(full_v_cache[l], _device_id, meta.dtype, total_len, meta.nkvh, meta.dh) ||
                    !match(reinterpret_cast<uintptr_t>(full_v_cache[l]->data())) ||
                    !match(0) || !match(0) || !match(0) || !match(0)) {
                    return false;
                }
            } else {
                const size_t keep = meta.linear_conv_kernel_dim - 1;
                const auto &hist = linear_qkv_history_gpu[l];
                if (!valid_tensor_2d(weights.linear_attn_qkv_w[l], _device_id, meta.dtype, qkv_dim, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_qkv_w[l]->data())) ||
                    !valid_tensor_2d(weights.linear_attn_z_w[l], _device_id, meta.dtype, val_dim, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_z_w[l]->data())) ||
                    !valid_tensor_2d(weights.linear_attn_a_w[l], _device_id, meta.dtype, meta.linear_num_value_heads, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_a_w[l]->data())) ||
                    !valid_tensor_2d(weights.linear_attn_b_w[l], _device_id, meta.dtype, meta.linear_num_value_heads, meta.hs) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_b_w[l]->data())) ||
                    !valid_tensor_2d(weights.linear_attn_o_w[l], _device_id, meta.dtype, meta.hs, val_dim) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_o_w[l]->data())) ||
                    !valid_tensor_1d(weights.linear_attn_norm_w[l], _device_id, meta.dtype, meta.linear_value_head_dim) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_norm_w[l]->data())) ||
                    !valid_tensor_3d(weights.linear_attn_conv_w[l], _device_id, meta.dtype, qkv_dim, 1, meta.linear_conv_kernel_dim) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_conv_w[l]->data())) ||
                    !valid_tensor_1d_param(weights.linear_attn_a_log[l], _device_id, meta.linear_num_value_heads) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_a_log[l]->data())) ||
                    !valid_tensor_1d_param(weights.linear_attn_dt_bias[l], _device_id, meta.linear_num_value_heads) ||
                    !match(reinterpret_cast<uintptr_t>(weights.linear_attn_dt_bias[l]->data())) ||
                    !valid_tensor_3d(linear_recurrent_state[l], _device_id, WGINFER_DTYPE_F32,
                                     meta.linear_num_value_heads, meta.linear_key_head_dim, meta.linear_value_head_dim) ||
                    !match(reinterpret_cast<uintptr_t>(linear_recurrent_state[l]->data()))) {
                    return false;
                }
                if (keep > 0) {
                    if (!valid_tensor_2d(hist, _device_id, meta.dtype, keep, qkv_dim) ||
                        !match(reinterpret_cast<uintptr_t>(hist->data()))) {
                        return false;
                    }
                } else {
                    if (!match(0)) {
                        return false;
                    }
                }
                if (!match(0)) {
                    return false;
                }
            }
        }
        return true;
    }

    bool validate_and_build_signature(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        const ModelWeights &weights,
        const std::vector<tensor_t> &full_k_cache,
        const std::vector<tensor_t> &full_v_cache,
        const std::vector<tensor_t> &linear_recurrent_state,
        const std::vector<tensor_t> &linear_qkv_history_gpu,
        size_t total_len,
        bool &has_linear,
        bool &has_full,
        std::vector<tensor_t> &packed_mlp_weights,
        std::vector<tensor_t> &packed_full_weights,
        std::vector<tensor_t> &packed_lin_weights,
        std::vector<uintptr_t> &signature) const {
        if (!valid_meta_basic(meta, layer_types)) {
            return false;
        }
        if (full_k_cache.size() != meta.nlayer || full_v_cache.size() != meta.nlayer ||
            linear_recurrent_state.size() != meta.nlayer || linear_qkv_history_gpu.size() != meta.nlayer) {
            return false;
        }

        const tensor_t &out_embed = weights.out_embed ? weights.out_embed : weights.in_embed;
        if (!valid_tensor_2d(weights.in_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !valid_tensor_2d(out_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !valid_tensor_1d(weights.out_norm_w, _device_id, meta.dtype, meta.hs)) {
            return false;
        }

        has_linear = false;
        has_full = false;
        for (LayerType lt : layer_types) {
            if (lt == LayerType::LinearAttention) {
                has_linear = true;
            } else if (lt == LayerType::FullAttention) {
                has_full = true;
            } else {
                return false;
            }
        }

        if (has_full) {
            if (meta.nh == 0 || meta.nkvh == 0 || meta.dh == 0 || meta.dh > 1024 ||
                (meta.nh % meta.nkvh) != 0 || (meta.dh % 2) != 0 || meta.theta <= 0.0f) {
                return false;
            }
            const size_t rotary_dim = static_cast<size_t>(meta.dh * meta.partial_rotary_factor) & ~1ULL;
            if (rotary_dim > meta.dh) {
                return false;
            }
        }
        if (has_linear) {
            if (meta.linear_conv_kernel_dim == 0 || meta.linear_num_key_heads == 0 ||
                meta.linear_num_value_heads == 0 || meta.linear_key_head_dim == 0 ||
                meta.linear_value_head_dim == 0 ||
                (meta.linear_num_value_heads % meta.linear_num_key_heads) != 0) {
                return false;
            }
        }

        packed_mlp_weights.resize(meta.nlayer);
        packed_full_weights.resize(meta.nlayer);
        packed_lin_weights.resize(meta.nlayer);
        signature.reserve(kHeaderFields + meta.nlayer * kLayerFields);

        signature.push_back(static_cast<uintptr_t>(meta.nlayer));
        signature.push_back(static_cast<uintptr_t>(meta.hs));
        signature.push_back(static_cast<uintptr_t>(meta.nh));
        signature.push_back(static_cast<uintptr_t>(meta.nkvh));
        signature.push_back(static_cast<uintptr_t>(meta.dh));
        signature.push_back(static_cast<uintptr_t>(meta.di));
        signature.push_back(static_cast<uintptr_t>(meta.voc));
        signature.push_back(static_cast<uintptr_t>(meta.dtype));
        signature.push_back(static_cast<uintptr_t>(float_bits(meta.epsilon)));
        signature.push_back(static_cast<uintptr_t>(float_bits(meta.theta)));
        signature.push_back(static_cast<uintptr_t>(meta.linear_num_key_heads));
        signature.push_back(static_cast<uintptr_t>(meta.linear_num_value_heads));
        signature.push_back(static_cast<uintptr_t>(meta.linear_key_head_dim));
        signature.push_back(static_cast<uintptr_t>(meta.linear_value_head_dim));
        signature.push_back(static_cast<uintptr_t>(meta.linear_conv_kernel_dim));
        signature.push_back(static_cast<uintptr_t>(float_bits(meta.partial_rotary_factor)));
        signature.push_back(reinterpret_cast<uintptr_t>(weights.in_embed->data()));
        signature.push_back(reinterpret_cast<uintptr_t>(out_embed->data()));
        signature.push_back(reinterpret_cast<uintptr_t>(weights.out_norm_w->data()));

        const size_t key_dim = meta.linear_num_key_heads * meta.linear_key_head_dim;
        const size_t val_dim = meta.linear_num_value_heads * meta.linear_value_head_dim;
        const size_t qkv_dim = 2 * key_dim + val_dim;
        const size_t q_dim = meta.nh * meta.dh * 2;
        const size_t kv_dim = meta.nkvh * meta.dh;
        const size_t o_in = meta.nh * meta.dh;

        for (size_t l = 0; l < meta.nlayer; ++l) {
            if (!valid_tensor_1d(weights.attn_norm_w.at(l), _device_id, meta.dtype, meta.hs) ||
                !valid_tensor_1d(weights.mlp_norm_w.at(l), _device_id, meta.dtype, meta.hs) ||
                !valid_tensor_2d(weights.mlp_gate_w.at(l), _device_id, meta.dtype, meta.di, meta.hs) ||
                !valid_tensor_2d(weights.mlp_up_w.at(l), _device_id, meta.dtype, meta.di, meta.hs) ||
                !valid_tensor_2d(weights.mlp_down_w.at(l), _device_id, meta.dtype, meta.hs, meta.di)) {
                return false;
            }
            packed_mlp_weights[l] = Tensor::joinRows({weights.mlp_gate_w[l], weights.mlp_up_w[l]});

            signature.push_back(static_cast<uintptr_t>(layer_types[l]));
            signature.push_back(reinterpret_cast<uintptr_t>(weights.attn_norm_w[l]->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(weights.mlp_norm_w[l]->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(weights.mlp_gate_w[l]->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(weights.mlp_up_w[l]->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(weights.mlp_down_w[l]->data()));

            if (layer_types[l] == LayerType::FullAttention) {
                if (!valid_tensor_2d(weights.full_attn_q_w.at(l), _device_id, meta.dtype, q_dim, meta.hs) ||
                    !valid_tensor_2d(weights.full_attn_k_w.at(l), _device_id, meta.dtype, kv_dim, meta.hs) ||
                    !valid_tensor_2d(weights.full_attn_v_w.at(l), _device_id, meta.dtype, kv_dim, meta.hs) ||
                    !valid_tensor_2d(weights.full_attn_o_w.at(l), _device_id, meta.dtype, meta.hs, o_in) ||
                    !valid_tensor_1d(weights.full_attn_q_norm_w.at(l), _device_id, meta.dtype, meta.dh) ||
                    !valid_tensor_1d(weights.full_attn_k_norm_w.at(l), _device_id, meta.dtype, meta.dh) ||
                    !valid_kv_cache_3d(full_k_cache[l], _device_id, meta.dtype, total_len, meta.nkvh, meta.dh) ||
                    !valid_kv_cache_3d(full_v_cache[l], _device_id, meta.dtype, total_len, meta.nkvh, meta.dh)) {
                    return false;
                }
                packed_full_weights[l] = Tensor::joinRows({
                    weights.full_attn_q_w[l],
                    weights.full_attn_k_w[l],
                    weights.full_attn_v_w[l],
                });
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_q_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_k_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_v_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_o_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_q_norm_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.full_attn_k_norm_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(full_k_cache[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(full_v_cache[l]->data()));
                signature.push_back(0);
                signature.push_back(0);
                signature.push_back(0);
                signature.push_back(0);
            } else {
                const size_t keep = meta.linear_conv_kernel_dim - 1;
                const auto &hist = linear_qkv_history_gpu[l];
                if (!valid_tensor_2d(weights.linear_attn_qkv_w.at(l), _device_id, meta.dtype, qkv_dim, meta.hs) ||
                    !valid_tensor_2d(weights.linear_attn_z_w.at(l), _device_id, meta.dtype, val_dim, meta.hs) ||
                    !valid_tensor_2d(weights.linear_attn_a_w.at(l), _device_id, meta.dtype, meta.linear_num_value_heads, meta.hs) ||
                    !valid_tensor_2d(weights.linear_attn_b_w.at(l), _device_id, meta.dtype, meta.linear_num_value_heads, meta.hs) ||
                    !valid_tensor_2d(weights.linear_attn_o_w.at(l), _device_id, meta.dtype, meta.hs, val_dim) ||
                    !valid_tensor_1d(weights.linear_attn_norm_w.at(l), _device_id, meta.dtype, meta.linear_value_head_dim) ||
                    !valid_tensor_3d(weights.linear_attn_conv_w.at(l), _device_id, meta.dtype, qkv_dim, 1, meta.linear_conv_kernel_dim) ||
                    !valid_tensor_1d_param(weights.linear_attn_a_log.at(l), _device_id, meta.linear_num_value_heads) ||
                    !valid_tensor_1d_param(weights.linear_attn_dt_bias.at(l), _device_id, meta.linear_num_value_heads) ||
                    !valid_tensor_3d(linear_recurrent_state[l], _device_id, WGINFER_DTYPE_F32,
                                     meta.linear_num_value_heads, meta.linear_key_head_dim, meta.linear_value_head_dim)) {
                    return false;
                }
                if (keep > 0 && !valid_tensor_2d(hist, _device_id, meta.dtype, keep, qkv_dim)) {
                    return false;
                }
                packed_lin_weights[l] = Tensor::joinRows({
                    weights.linear_attn_qkv_w[l],
                    weights.linear_attn_z_w[l],
                    weights.linear_attn_a_w[l],
                    weights.linear_attn_b_w[l],
                });
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_qkv_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_z_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_a_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_b_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_o_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_norm_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_conv_w[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_a_log[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(weights.linear_attn_dt_bias[l]->data()));
                signature.push_back(reinterpret_cast<uintptr_t>(linear_recurrent_state[l]->data()));
                signature.push_back((keep > 0 && hist) ? reinterpret_cast<uintptr_t>(hist->data()) : 0);
                signature.push_back(0);
            }
        }
        return true;
    }

    void ensure_mode_buffers(const ModelMeta &meta, bool has_linear, bool has_full) {
        if (has_full && !_full_buffers_ready) {
            const size_t q_dim = meta.nh * meta.dh * 2;
            const size_t kv_dim = meta.nkvh * meta.dh;
            const size_t o_in = meta.nh * meta.dh;
            _d_full_qkv = Tensor::create({1, q_dim + 2 * kv_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_q = Tensor::create({1, q_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_k = Tensor::create({1, kv_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_v = Tensor::create({1, kv_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_q_rope = Tensor::create({1, meta.nh, meta.dh}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_gate = Tensor::create({1, o_in}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_attn_out = Tensor::create({1, meta.nh, meta.dh}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_full_attn_out_flat = _d_full_attn_out->view({1, o_in});
            _d_full_gated = Tensor::create({1, o_in}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_partials = Tensor::create({meta.nh, _max_decode_splits, meta.dh + 2}, WGINFER_DTYPE_F32,
                                         WGINFER_DEVICE_NVIDIA, _device_id);
            _full_buffers_ready = true;
        }
        if (has_linear && !_linear_buffers_ready) {
            const size_t key_dim = meta.linear_num_key_heads * meta.linear_key_head_dim;
            const size_t val_dim = meta.linear_num_value_heads * meta.linear_value_head_dim;
            const size_t qkv_dim = 2 * key_dim + val_dim;
            const size_t total_dim = qkv_dim + val_dim + 2 * meta.linear_num_value_heads;
            _d_lin_packed = Tensor::create({1, total_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_qkv = Tensor::create({1, qkv_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_z = Tensor::create({1, val_dim}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_a = Tensor::create({1, meta.linear_num_value_heads}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_b = Tensor::create({1, meta.linear_num_value_heads}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_q = Tensor::create({1, meta.linear_num_value_heads, meta.linear_key_head_dim}, meta.dtype,
                                      WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_k = Tensor::create({1, meta.linear_num_value_heads, meta.linear_key_head_dim}, meta.dtype,
                                      WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_v = Tensor::create({1, meta.linear_num_value_heads, meta.linear_value_head_dim}, meta.dtype,
                                      WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_g = Tensor::create({1, meta.linear_num_value_heads}, WGINFER_DTYPE_F32,
                                      WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_beta = Tensor::create({1, meta.linear_num_value_heads}, WGINFER_DTYPE_F32,
                                         WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_core_attn = Tensor::create({1, meta.linear_num_value_heads, meta.linear_value_head_dim}, meta.dtype,
                                              WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_gated = Tensor::create({meta.linear_num_value_heads, meta.linear_value_head_dim}, meta.dtype,
                                          WGINFER_DEVICE_NVIDIA, _device_id);
            _d_lin_gated_flat = _d_lin_gated->view({1, val_dim});
            _linear_buffers_ready = true;
        }
    }

    void allocate_resources(const ModelMeta &meta, bool has_linear, bool has_full) {
        int can_map = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, _device_id));
        _use_mapped_host = (can_map != 0);

        int sm_count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, _device_id));
        const size_t target_splits = (static_cast<size_t>(std::max(sm_count, 1)) * 4) / std::max<size_t>(1, meta.nkvh);
        _max_decode_splits = std::min<size_t>(kMaxDecodeSplits, std::max<size_t>(32, target_splits));

        CUDA_CHECK(cudaStreamCreateWithFlags(&_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&_sync_event, cudaEventDisableTiming));
        if (_use_mapped_host) {
            CUDA_CHECK(cudaHostAlloc(&_h_meta, sizeof(DecodeStepMeta), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&_h_meta_dev, _h_meta, 0));
            CUDA_CHECK(cudaHostAlloc(&_h_token, sizeof(int64_t), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&_h_token_dev, _h_token, 0));
        } else {
            CUDA_CHECK(cudaMallocHost(&_h_meta, sizeof(DecodeStepMeta)));
            CUDA_CHECK(cudaMallocHost(&_h_token, sizeof(int64_t)));
        }

        _d_meta = Tensor::create({sizeof(DecodeStepMeta)}, WGINFER_DTYPE_BYTE, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_x = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_x_norm = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_attn_proj = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_gate = Tensor::create({1, meta.di}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_up = Tensor::create({1, meta.di}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_gate_up = Tensor::create({1, 2 * meta.di}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_mlp_out = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_logits = Tensor::create({1, meta.voc}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_max_idx = Tensor::create({1}, WGINFER_DTYPE_I64, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_max_val = Tensor::create({1}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_argmax_ws = Tensor::create({std::max<size_t>(1, ops::nvidia::argmax_workspace_bytes(meta.voc))},
                                      WGINFER_DTYPE_BYTE, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_gemv_norm_ws = Tensor::create({16}, WGINFER_DTYPE_BYTE, WGINFER_DEVICE_NVIDIA, _device_id);
        CUDA_CHECK(cudaMemsetAsync(_d_gemv_norm_ws->data(), 0, 16, _stream));
        _d_lm_argmax_ws = Tensor::create({std::max<size_t>(16, nvidia::decode_gemv_argmax_workspace_bytes())},
                                         WGINFER_DTYPE_BYTE, WGINFER_DEVICE_NVIDIA, _device_id);
        CUDA_CHECK(cudaMemsetAsync(_d_lm_argmax_ws->data(), 0, 16, _stream));
        ensure_mode_buffers(meta, has_linear, has_full);
        _buffers_ready = true;
    }

    void enqueue_decode_ops(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        const ModelWeights &weights,
        const std::vector<tensor_t> &full_k_cache,
        const std::vector<tensor_t> &full_v_cache,
        const std::vector<tensor_t> &linear_recurrent_state,
        const std::vector<tensor_t> &linear_qkv_history_gpu,
        const std::vector<tensor_t> &packed_mlp_weights,
        const std::vector<tensor_t> &packed_full_weights,
        const std::vector<tensor_t> &packed_lin_weights,
        const DecodeStepMeta *mapped_meta,
        wginferStream_t stream) const {
        auto *d_meta = reinterpret_cast<DecodeStepMeta *>(_d_meta->data());
        const size_t key_dim = meta.linear_num_key_heads * meta.linear_key_head_dim;
        const size_t val_dim = meta.linear_num_value_heads * meta.linear_value_head_dim;
        const size_t qkv_dim = 2 * key_dim + val_dim;
        const float q_scale = meta.linear_key_head_dim == 0
            ? 1.0f
            : std::pow(static_cast<float>(meta.linear_key_head_dim), -0.5f);

        const size_t q_dim = meta.nh * meta.dh * 2;
        const size_t kv_dim = meta.nkvh * meta.dh;
        const size_t rotary_dim = static_cast<size_t>(meta.dh * meta.partial_rotary_factor) & ~1ULL;
        const float attn_scale = meta.dh == 0 ? 1.0f : std::pow(static_cast<float>(meta.dh), -0.5f);
        const size_t elem_size = _d_x->elementSize();

        launch_decode_entry_embed_rms_norm(
            d_meta, mapped_meta, _d_x->data(), _d_x_norm->data(),
            weights.in_embed->data(), weights.attn_norm_w[0]->data(),
            meta.dtype, meta.hs, meta.epsilon, reinterpret_cast<cudaStream_t>(stream));

        for (size_t l = 0; l < meta.nlayer; ++l) {
            const tensor_t *attn_out_tensor = nullptr;
            const tensor_t *o_proj_w = nullptr;
            if (layer_types[l] == LayerType::LinearAttention) {
                const std::byte *qkv_ptr = nullptr;
                const std::byte *z_ptr = nullptr;
                const std::byte *a_ptr = nullptr;
                const std::byte *b_ptr = nullptr;
                if (packed_lin_weights[l]) {
                    if (!nvidia::try_decode_gemv(
                            _d_lin_packed->data(),
                            _d_x_norm->data(),
                            packed_lin_weights[l]->data(),
                            meta.dtype,
                            packed_lin_weights[l]->shape()[0],
                            meta.hs,
                            stream)) {
                        ops::linear(_d_lin_packed, _d_x_norm, packed_lin_weights[l], nullptr, stream);
                    }
                    qkv_ptr = _d_lin_packed->data();
                    z_ptr = qkv_ptr + qkv_dim * elem_size;
                    a_ptr = qkv_ptr + (qkv_dim + val_dim) * elem_size;
                    b_ptr = a_ptr + meta.linear_num_value_heads * elem_size;
                } else {
                    ops::linear(_d_lin_qkv, _d_x_norm, weights.linear_attn_qkv_w[l], nullptr, stream);
                    ops::linear(_d_lin_z, _d_x_norm, weights.linear_attn_z_w[l], nullptr, stream);
                    ops::linear(_d_lin_a, _d_x_norm, weights.linear_attn_a_w[l], nullptr, stream);
                    ops::linear(_d_lin_b, _d_x_norm, weights.linear_attn_b_w[l], nullptr, stream);
                    qkv_ptr = _d_lin_qkv->data();
                    z_ptr = _d_lin_z->data();
                    a_ptr = _d_lin_a->data();
                    b_ptr = _d_lin_b->data();
                }

                std::byte *conv_state_ptr =
                    (meta.linear_conv_kernel_dim > 1 && linear_qkv_history_gpu[l])
                        ? linear_qkv_history_gpu[l]->data()
                        : nullptr;
                std::byte *state_ptr = linear_recurrent_state[l]->data();
                if (!nvidia::try_linear_attn_decode_fused(
                        _d_lin_gated->data(),
                        conv_state_ptr,
                        state_ptr,
                        qkv_ptr,
                        z_ptr,
                        a_ptr,
                        b_ptr,
                        weights.linear_attn_conv_w[l]->data(),
                        weights.linear_attn_a_log[l]->data(),
                        weights.linear_attn_dt_bias[l]->data(),
                        weights.linear_attn_norm_w[l]->data(),
                        meta.dtype,
                        weights.linear_attn_a_log[l]->dtype(),
                        weights.linear_attn_dt_bias[l]->dtype(),
                        meta.linear_num_key_heads,
                        meta.linear_num_value_heads,
                        meta.linear_key_head_dim,
                        meta.linear_value_head_dim,
                        meta.linear_conv_kernel_dim,
                        1e-6f,
                        q_scale,
                        meta.epsilon,
                        stream)) {
                    nvidia::linear_attn_decode_prep(
                        _d_lin_q->data(),
                        _d_lin_k->data(),
                        _d_lin_v->data(),
                        reinterpret_cast<std::byte *>(_d_lin_g->data()),
                        reinterpret_cast<std::byte *>(_d_lin_beta->data()),
                        conv_state_ptr,
                        qkv_ptr,
                        a_ptr,
                        b_ptr,
                        weights.linear_attn_conv_w[l]->data(),
                        weights.linear_attn_a_log[l]->data(),
                        weights.linear_attn_dt_bias[l]->data(),
                        meta.dtype,
                        weights.linear_attn_a_log[l]->dtype(),
                        weights.linear_attn_dt_bias[l]->dtype(),
                        meta.linear_num_key_heads,
                        meta.linear_num_value_heads,
                        meta.linear_key_head_dim,
                        meta.linear_value_head_dim,
                        meta.linear_conv_kernel_dim,
                        1e-6f,
                        q_scale,
                        stream);

                    ops::nvidia::linear_attention(
                        _d_lin_core_attn->data(),
                        _d_lin_q->data(),
                        _d_lin_k->data(),
                        _d_lin_v->data(),
                        _d_lin_g->data(),
                        _d_lin_beta->data(),
                        state_ptr,
                        state_ptr,
                        meta.dtype,
                        WGINFER_DTYPE_F32,
                        WGINFER_DTYPE_F32,
                        WGINFER_DTYPE_F32,
                        1,
                        meta.linear_num_value_heads,
                        meta.linear_key_head_dim,
                        meta.linear_value_head_dim,
                        stream);

                    ops::nvidia::gated_rms_norm(
                        _d_lin_gated->data(),
                        _d_lin_core_attn->data(),
                        z_ptr,
                        weights.linear_attn_norm_w[l]->data(),
                        meta.dtype,
                        meta.linear_num_value_heads,
                        meta.linear_value_head_dim,
                        meta.epsilon,
                        stream);
                }

                attn_out_tensor = &_d_lin_gated_flat;
                o_proj_w = &weights.linear_attn_o_w[l];
            } else {
                const std::byte *q_ptr = nullptr;
                const std::byte *k_ptr = nullptr;
                const std::byte *v_ptr = nullptr;
                if (packed_full_weights[l]) {
                    if (!nvidia::try_decode_gemv(
                            _d_full_qkv->data(),
                            _d_x_norm->data(),
                            packed_full_weights[l]->data(),
                            meta.dtype,
                            packed_full_weights[l]->shape()[0],
                            meta.hs,
                            stream)) {
                        ops::linear(_d_full_qkv, _d_x_norm, packed_full_weights[l], nullptr, stream);
                    }
                    q_ptr = _d_full_qkv->data();
                    k_ptr = q_ptr + q_dim * elem_size;
                    v_ptr = k_ptr + kv_dim * elem_size;
                } else {
                    ops::linear(_d_full_q, _d_x_norm, weights.full_attn_q_w[l], nullptr, stream);
                    ops::linear(_d_full_k, _d_x_norm, weights.full_attn_k_w[l], nullptr, stream);
                    ops::linear(_d_full_v, _d_x_norm, weights.full_attn_v_w[l], nullptr, stream);
                    q_ptr = _d_full_q->data();
                    k_ptr = _d_full_k->data();
                    v_ptr = _d_full_v->data();
                }

                nvidia::full_attn_prep_decode_device(
                    _d_full_q_rope->data(),
                    _d_full_gate->data(),
                    full_k_cache[l]->data(),
                    full_v_cache[l]->data(),
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    weights.full_attn_q_norm_w[l]->data(),
                    weights.full_attn_k_norm_w[l]->data(),
                    meta.dtype,
                    meta.nh,
                    meta.nkvh,
                    meta.dh,
                    rotary_dim,
                    &d_meta->start_pos,
                    meta.epsilon,
                    meta.theta,
                    stream);

                ops::nvidia::contiguous_decode_attention_device(
                    _d_full_gated->data(),
                    _d_full_q_rope->data(),
                    full_k_cache[l]->data(),
                    full_v_cache[l]->data(),
                    reinterpret_cast<float *>(_d_partials->data()),
                    meta.dtype,
                    meta.nh,
                    meta.nkvh,
                    meta.dh,
                    meta.dh,
                    &d_meta->total_len,
                    attn_scale,
                    _max_decode_splits,
                    stream,
                    _d_full_gate->data());

                attn_out_tensor = &_d_full_gated;
                o_proj_w = &weights.full_attn_o_w[l];
            }

            if (!nvidia::try_decode_gemv_add_rms_norm(
                    _d_x_norm->data(),
                    _d_x->data(),
                    (*attn_out_tensor)->data(),
                    (*o_proj_w)->data(),
                    weights.mlp_norm_w[l]->data(),
                    _d_gemv_norm_ws->data(),
                    meta.dtype,
                    meta.hs,
                    (*o_proj_w)->shape()[1],
                    meta.epsilon,
                    stream)) {
                ops::linear(_d_attn_proj, *attn_out_tensor, *o_proj_w, nullptr, stream);
                ops::nvidia::fused_add_rms_norm(_d_x_norm->data(), _d_x->data(), _d_attn_proj->data(),
                                                weights.mlp_norm_w[l]->data(), meta.dtype, 1, meta.hs,
                                                meta.epsilon, stream);
            }

            if (packed_mlp_weights[l]) {
                if (!nvidia::try_decode_gemv_swiglu(
                        _d_gate->data(),
                        _d_x_norm->data(),
                        packed_mlp_weights[l]->data(),
                        meta.dtype,
                        meta.di,
                        meta.hs,
                        stream)) {
                    ops::linear(_d_gate_up, _d_x_norm, packed_mlp_weights[l], nullptr, stream);
                    ops::nvidia::swiglu(_d_gate->data(), _d_gate_up->data(),
                                        _d_gate_up->data() + meta.di * elem_size,
                                        meta.dtype, meta.di, stream);
                }
            } else {
                ops::linear(_d_gate, _d_x_norm, weights.mlp_gate_w[l], nullptr, stream);
                ops::linear(_d_up, _d_x_norm, weights.mlp_up_w[l], nullptr, stream);
                ops::nvidia::swiglu(_d_gate->data(), _d_gate->data(), _d_up->data(), meta.dtype, meta.di, stream);
            }

            const auto &next_norm = (l + 1 < meta.nlayer) ? weights.attn_norm_w[l + 1] : weights.out_norm_w;
            if (!nvidia::try_decode_gemv_add_rms_norm(
                    _d_x_norm->data(),
                    _d_x->data(),
                    _d_gate->data(),
                    weights.mlp_down_w[l]->data(),
                    next_norm->data(),
                    _d_gemv_norm_ws->data(),
                    meta.dtype,
                    meta.hs,
                    meta.di,
                    meta.epsilon,
                    stream)) {
                ops::linear(_d_mlp_out, _d_gate, weights.mlp_down_w[l], nullptr, stream);
                ops::nvidia::fused_add_rms_norm(_d_x_norm->data(), _d_x->data(), _d_mlp_out->data(),
                                                next_norm->data(), meta.dtype, 1, meta.hs,
                                                meta.epsilon, stream);
            }
        }

        const tensor_t &out_embed = weights.out_embed ? weights.out_embed : weights.in_embed;
        int64_t *max_idx_out = _use_mapped_host ? _h_token_dev : reinterpret_cast<int64_t *>(_d_max_idx->data());
        if (!nvidia::try_decode_gemv_argmax(
                max_idx_out,
                _d_x_norm->data(),
                out_embed->data(),
                _d_lm_argmax_ws->data(),
                meta.dtype,
                meta.voc,
                meta.hs,
                stream)) {
            ops::linear(_d_logits, _d_x_norm, out_embed, nullptr, stream);
            ops::nvidia::argmax(max_idx_out, _d_max_val->data(),
                                _d_logits->data(), meta.dtype, meta.voc, stream, _d_argmax_ws->data());
        }
    }

    void reset_graph() {
        if (_exec) {
            const auto *api = wginfer::core::context().runtime().api();
            device::ScopedDevice device_scope(api, _device_id);
            cudaGraphExecDestroy(_exec);
            _exec = nullptr;
        }
        _warmed_up = false;
        _captured_sig.clear();
    }

    void release_all() {
        int previous = -1;
        const bool switched = (cudaGetDevice(&previous) == cudaSuccess && previous != _device_id);
        if (switched) {
            cudaSetDevice(_device_id);
        }
        if (_stream) {
            cudaStreamSynchronize(_stream);
        }
        if (_exec) {
            cudaGraphExecDestroy(_exec);
            _exec = nullptr;
        }
        if (_sync_event) {
            cudaEventDestroy(_sync_event);
            _sync_event = nullptr;
        }
        if (_stream) {
            cudaStreamDestroy(_stream);
            _stream = nullptr;
        }
        if (_h_meta) {
            cudaFreeHost(_h_meta);
            _h_meta = nullptr;
            _h_meta_dev = nullptr;
        }
        if (_h_token) {
            cudaFreeHost(_h_token);
            _h_token = nullptr;
            _h_token_dev = nullptr;
        }
        _d_meta.reset();
        _d_x.reset();
        _d_x_norm.reset();
        _d_attn_proj.reset();
        _d_gate.reset();
        _d_up.reset();
        _d_gate_up.reset();
        _d_mlp_out.reset();
        _d_logits.reset();
        _d_max_idx.reset();
        _d_max_val.reset();
        _d_argmax_ws.reset();
        _d_gemv_norm_ws.reset();
        _d_lm_argmax_ws.reset();

        _d_full_qkv.reset();
        _d_full_q.reset();
        _d_full_k.reset();
        _d_full_v.reset();
        _d_full_q_rope.reset();
        _d_full_gate.reset();
        _d_full_attn_out.reset();
        _d_full_attn_out_flat.reset();
        _d_full_gated.reset();
        _d_partials.reset();

        _d_lin_packed.reset();
        _d_lin_qkv.reset();
        _d_lin_z.reset();
        _d_lin_a.reset();
        _d_lin_b.reset();
        _d_lin_q.reset();
        _d_lin_k.reset();
        _d_lin_v.reset();
        _d_lin_g.reset();
        _d_lin_beta.reset();
        _d_lin_core_attn.reset();
        _d_lin_gated.reset();
        _d_lin_gated_flat.reset();

        if (switched && previous >= 0) {
            cudaSetDevice(previous);
        }
    }

    int _device_id;
    cudaStream_t _stream = nullptr;
    cudaEvent_t _sync_event = nullptr;
    cudaGraphExec_t _exec = nullptr;
    bool _buffers_ready = false;
    bool _full_buffers_ready = false;
    bool _linear_buffers_ready = false;
    bool _warmed_up = false;
    bool _use_mapped_host = false;

    DecodeStepMeta *_h_meta = nullptr;
    DecodeStepMeta *_h_meta_dev = nullptr;
    int64_t *_h_token = nullptr;
    int64_t *_h_token_dev = nullptr;
    size_t _max_decode_splits = kMaxDecodeSplits;

    tensor_t _d_meta;
    tensor_t _d_x;
    tensor_t _d_x_norm;
    tensor_t _d_attn_proj;
    tensor_t _d_gate;
    tensor_t _d_up;
    tensor_t _d_gate_up;
    tensor_t _d_mlp_out;
    tensor_t _d_logits;
    tensor_t _d_max_idx;
    tensor_t _d_max_val;
    tensor_t _d_argmax_ws;
    tensor_t _d_gemv_norm_ws;
    tensor_t _d_lm_argmax_ws;

    tensor_t _d_full_qkv;
    tensor_t _d_full_q;
    tensor_t _d_full_k;
    tensor_t _d_full_v;
    tensor_t _d_full_q_rope;
    tensor_t _d_full_gate;
    tensor_t _d_full_attn_out;
    tensor_t _d_full_attn_out_flat;
    tensor_t _d_full_gated;
    tensor_t _d_partials;

    tensor_t _d_lin_packed;
    tensor_t _d_lin_qkv;
    tensor_t _d_lin_z;
    tensor_t _d_lin_a;
    tensor_t _d_lin_b;
    tensor_t _d_lin_q;
    tensor_t _d_lin_k;
    tensor_t _d_lin_v;
    tensor_t _d_lin_g;
    tensor_t _d_lin_beta;
    tensor_t _d_lin_core_attn;
    tensor_t _d_lin_gated;
    tensor_t _d_lin_gated_flat;

    std::vector<uintptr_t> _captured_sig;
};

} // namespace

std::unique_ptr<DecodeGraph> create_nvidia_decode_graph(int device_id) {
    return std::make_unique<NvidiaDecodeGraph>(device_id);
}

} // namespace wginfer::models::qwen3_5
