#include "../decode_graph.hpp"
#include "../model.hpp"

#include "../../../core/context/context.hpp"
#include "../../../device/scoped_device.hpp"
#include "../../../kv_cache/page_pool.hpp"
#include "../../../ops/add/op.hpp"
#include "../../../ops/argmax/nvidia/argmax_nvidia.cuh"
#include "../../../ops/embedding/nvidia/embedding_nvidia.cuh"
#include "../../../ops/linear/op.hpp"
#include "../../../ops/rms_norm/nvidia/rms_norm_nvidia.cuh"
#include "../../../ops/rope/nvidia/rope_nvidia.cuh"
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

namespace wginfer::models::qwen2 {

namespace {

constexpr size_t kMaxDecodeSplits = 128;

struct DecodeStepMeta {
    int64_t token_id;
    int64_t pos_id;
    int64_t write_row;
    size_t total_len;
};

__global__ void load_decode_meta_kernel(DecodeStepMeta *dst, const DecodeStepMeta *src) {
    static_assert(sizeof(DecodeStepMeta) == 4 * sizeof(uint64_t));
    if (threadIdx.x < 4) {
        reinterpret_cast<uint64_t *>(dst)[threadIdx.x] =
            reinterpret_cast<const uint64_t *>(src)[threadIdx.x];
    }
}

__global__ void copy_page_ids_kernel(int32_t *dst, const int32_t *src, size_t count) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < count) {
        dst[idx] = src[idx];
    }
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

bool valid_tensor_2d(const Tensor *t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype && t->ndim() == 2 &&
           t->shape()[0] == d0 && t->shape()[1] == d1;
}

bool valid_tensor_2d(const tensor_t &t, int device_id, wginferDataType_t dtype, size_t d0, size_t d1) {
    return valid_tensor_2d(t.get(), device_id, dtype, d0, d1);
}

bool valid_kv_pool_tensor(const Tensor *t, int device_id, wginferDataType_t dtype) {
    return t && t->deviceType() == WGINFER_DEVICE_NVIDIA && t->deviceId() == device_id &&
           t->isContiguous() && t->dtype() == dtype;
}

bool valid_kv_pool_tensor(const tensor_t &t, int device_id, wginferDataType_t dtype) {
    return valid_kv_pool_tensor(t.get(), device_id, dtype);
}

const Tensor *optional_bias_raw(const tensor_t &bias) {
    return (bias && bias->numel() != 0) ? bias.get() : nullptr;
}

tensor_t optional_bias_ptr(const tensor_t &bias) {
    return bias && bias->numel() == 0 ? nullptr : bias;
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

    std::optional<int64_t> try_infer_greedy(
        const ModelMeta &meta,
        const ModelWeights &weights,
        const KVPagePool &pool,
        const KVPageTable &pages,
        uint64_t request_id,
        uint64_t request_epoch,
        int64_t token_id,
        size_t start_pos,
        size_t total_len,
        size_t write_row,
        bool &need_sync_from_default) override {
        const char *disable = std::getenv("WGINFER_DISABLE_CUDA_GRAPH");
        if (disable && std::strcmp(disable, "1") == 0) {
            return std::nullopt;
        }

        wginfer::core::context().setDevice(WGINFER_DEVICE_NVIDIA, _device_id);
        const auto *api = wginfer::core::context().runtime().api();
        device::ScopedDevice device_scope(api, _device_id);

        std::vector<tensor_t> packed_qkv_weights;
        std::vector<tensor_t> packed_qkv_biases;
        std::vector<tensor_t> packed_mlp_weights;
        const bool fast_replay = _exec && matches_captured_signature(meta, weights, pool, pages);
        if (!fast_replay) {
            std::vector<uintptr_t> signature;
            if (!validate_and_build_signature(meta, weights, pool, pages, packed_qkv_weights, packed_qkv_biases,
                                              packed_mlp_weights, signature)) {
                reset_graph();
                return std::nullopt;
            }
            if (!_buffers_ready) {
                allocate_resources(meta, pool);
            } else if (signature != _captured_sig) {
                // Re-warm and re-capture if weights, KV pool, or meta dimensions changed.
                reset_graph();
                if (_pool_pages_capacity < pool.numPages()) {
                    allocate_page_buffers(pool.numPages());
                }
            }
            _captured_sig = std::move(signature);
        }

        if (need_sync_from_default) {
            CUDA_CHECK(cudaEventRecord(_sync_event, nullptr));
            CUDA_CHECK(cudaStreamWaitEvent(_stream, _sync_event, 0));
            need_sync_from_default = false;
        }

        _h_meta->token_id = token_id;
        _h_meta->pos_id = static_cast<int64_t>(start_pos);
        _h_meta->write_row = static_cast<int64_t>(write_row);
        _h_meta->total_len = total_len;
        std::atomic_thread_fence(std::memory_order_release);

        try {
            upload_page_table(pages, request_id, request_epoch);
        } catch (...) {
            _last_request_id = 0;
            _last_uploaded_pages = 0;
            throw;
        }

        const auto wginfer_stream = reinterpret_cast<wginferStream_t>(_stream);
        auto launch_step = [&]() {
            if (_use_mapped_host) {
                load_decode_meta_kernel<<<1, 4, 0, _stream>>>(
                    reinterpret_cast<DecodeStepMeta *>(_d_meta->data()), _h_meta_dev);
                CUDA_CHECK(cudaGetLastError());
                enqueue_decode_ops(meta, weights, pool, packed_qkv_weights, packed_qkv_biases,
                                   packed_mlp_weights, wginfer_stream);
            } else {
                CUDA_CHECK(cudaMemcpyAsync(_d_meta->data(), _h_meta, sizeof(DecodeStepMeta),
                                           cudaMemcpyHostToDevice, _stream));
                enqueue_decode_ops(meta, weights, pool, packed_qkv_weights, packed_qkv_biases,
                                   packed_mlp_weights, wginfer_stream);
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
    bool matches_captured_signature(
        const ModelMeta &meta,
        const ModelWeights &weights,
        const KVPagePool &pool,
        const KVPageTable &pages) const {
        constexpr size_t kHeaderFields = 15;
        constexpr size_t kLayerFields = 14;
        if (_captured_sig.size() != kHeaderFields + meta.nlayer * kLayerFields) {
            return false;
        }
        if (meta.nlayer == 0 || meta.hs == 0 || meta.nh == 0 || meta.nkvh == 0 ||
            meta.dh == 0 || meta.di == 0 || meta.voc == 0 || meta.dh > 1024 ||
            (meta.nh % meta.nkvh) != 0 || (meta.dh % 2) != 0 || meta.theta <= 0.0f) {
            return false;
        }
        if (pool.pageSize() == 0 || pool.numPages() == 0 || pages.ids().size() > pool.numPages()) {
            return false;
        }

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
            !match(static_cast<uintptr_t>(pool.pageSize())) ||
            !match(static_cast<uintptr_t>(pool.numPages()))) {
            return false;
        }
        if (!valid_tensor_2d(weights.in_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(weights.in_embed->data())) ||
            !valid_tensor_2d(weights.out_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(weights.out_embed->data())) ||
            !valid_tensor_1d(weights.out_norm_w, _device_id, meta.dtype, meta.hs) ||
            !match(reinterpret_cast<uintptr_t>(weights.out_norm_w->data()))) {
            return false;
        }

        const size_t q_width = meta.nh * meta.dh;
        const size_t kv_width = meta.nkvh * meta.dh;
        for (size_t l = 0; l < meta.nlayer; ++l) {
            const auto &attn_norm = weights.attn_norm_w[l];
            const auto &qw = weights.attn_q_w[l];
            const auto &kw = weights.attn_k_w[l];
            const auto &vw = weights.attn_v_w[l];
            const Tensor *qb = optional_bias_raw(weights.attn_q_b[l]);
            const Tensor *kb = optional_bias_raw(weights.attn_k_b[l]);
            const Tensor *vb = optional_bias_raw(weights.attn_v_b[l]);
            const auto &ow = weights.attn_o_w[l];
            const auto &mlp_norm = weights.mlp_norm_w[l];
            const auto &gate_w = weights.mlp_gate_w[l];
            const auto &up_w = weights.mlp_up_w[l];
            const auto &down_w = weights.mlp_down_w[l];
            const auto &k_pool = pool.keys(l);
            const auto &v_pool = pool.values(l);

            if (!valid_tensor_1d(attn_norm, _device_id, meta.dtype, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(attn_norm->data())) ||
                !valid_tensor_2d(qw, _device_id, meta.dtype, q_width, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(qw->data())) ||
                !valid_tensor_2d(kw, _device_id, meta.dtype, kv_width, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(kw->data())) ||
                !valid_tensor_2d(vw, _device_id, meta.dtype, kv_width, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(vw->data()))) {
                return false;
            }
            if (qb || kb || vb) {
                if (!valid_tensor_1d(qb, _device_id, meta.dtype, q_width) ||
                    !match(reinterpret_cast<uintptr_t>(qb->data())) ||
                    !valid_tensor_1d(kb, _device_id, meta.dtype, kv_width) ||
                    !match(reinterpret_cast<uintptr_t>(kb->data())) ||
                    !valid_tensor_1d(vb, _device_id, meta.dtype, kv_width) ||
                    !match(reinterpret_cast<uintptr_t>(vb->data()))) {
                    return false;
                }
            } else {
                if (!match(0) || !match(0) || !match(0)) {
                    return false;
                }
            }
            if (!valid_tensor_2d(ow, _device_id, meta.dtype, meta.hs, q_width) ||
                !match(reinterpret_cast<uintptr_t>(ow->data())) ||
                !valid_tensor_1d(mlp_norm, _device_id, meta.dtype, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(mlp_norm->data())) ||
                !valid_tensor_2d(gate_w, _device_id, meta.dtype, meta.di, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(gate_w->data())) ||
                !valid_tensor_2d(up_w, _device_id, meta.dtype, meta.di, meta.hs) ||
                !match(reinterpret_cast<uintptr_t>(up_w->data())) ||
                !valid_tensor_2d(down_w, _device_id, meta.dtype, meta.hs, meta.di) ||
                !match(reinterpret_cast<uintptr_t>(down_w->data())) ||
                !valid_kv_pool_tensor(k_pool, _device_id, meta.dtype) ||
                !match(reinterpret_cast<uintptr_t>(k_pool->data())) ||
                !valid_kv_pool_tensor(v_pool, _device_id, meta.dtype) ||
                !match(reinterpret_cast<uintptr_t>(v_pool->data()))) {
                return false;
            }
        }
        return true;
    }

    bool validate_and_build_signature(
        const ModelMeta &meta,
        const ModelWeights &weights,
        const KVPagePool &pool,
        const KVPageTable &pages,
        std::vector<tensor_t> &packed_qkv_weights,
        std::vector<tensor_t> &packed_qkv_biases,
        std::vector<tensor_t> &packed_mlp_weights,
        std::vector<uintptr_t> &signature) const {
        if (meta.nlayer == 0 || meta.hs == 0 || meta.nh == 0 || meta.nkvh == 0 ||
            meta.dh == 0 || meta.di == 0 || meta.voc == 0 || meta.dh > 1024 ||
            (meta.nh % meta.nkvh) != 0 || (meta.dh % 2) != 0 || meta.theta <= 0.0f) {
            return false;
        }
        if (meta.dtype != WGINFER_DTYPE_F32 && meta.dtype != WGINFER_DTYPE_F16 &&
            meta.dtype != WGINFER_DTYPE_BF16) {
            return false;
        }
        if (pool.pageSize() == 0 || pool.numPages() == 0 || pages.ids().size() > pool.numPages()) {
            return false;
        }
        if (!valid_tensor_2d(weights.in_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !valid_tensor_2d(weights.out_embed, _device_id, meta.dtype, meta.voc, meta.hs) ||
            !valid_tensor_1d(weights.out_norm_w, _device_id, meta.dtype, meta.hs)) {
            return false;
        }

        const size_t q_width = meta.nh * meta.dh;
        const size_t kv_width = meta.nkvh * meta.dh;
        const size_t qkv_width = q_width + 2 * kv_width;

        packed_qkv_weights.reserve(meta.nlayer);
        packed_qkv_biases.reserve(meta.nlayer);
        packed_mlp_weights.reserve(meta.nlayer);
        signature.reserve(15 + meta.nlayer * 14);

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
        signature.push_back(static_cast<uintptr_t>(pool.pageSize()));
        signature.push_back(static_cast<uintptr_t>(pool.numPages()));
        signature.push_back(reinterpret_cast<uintptr_t>(weights.in_embed->data()));
        signature.push_back(reinterpret_cast<uintptr_t>(weights.out_embed->data()));
        signature.push_back(reinterpret_cast<uintptr_t>(weights.out_norm_w->data()));

        for (size_t l = 0; l < meta.nlayer; ++l) {
            const auto &attn_norm = weights.attn_norm_w.at(l);
            const auto &qw = weights.attn_q_w.at(l);
            const auto &kw = weights.attn_k_w.at(l);
            const auto &vw = weights.attn_v_w.at(l);
            const auto qb = optional_bias_ptr(weights.attn_q_b.at(l));
            const auto kb = optional_bias_ptr(weights.attn_k_b.at(l));
            const auto vb = optional_bias_ptr(weights.attn_v_b.at(l));
            const auto &ow = weights.attn_o_w.at(l);
            const auto &mlp_norm = weights.mlp_norm_w.at(l);
            const auto &gate_w = weights.mlp_gate_w.at(l);
            const auto &up_w = weights.mlp_up_w.at(l);
            const auto &down_w = weights.mlp_down_w.at(l);
            const auto &k_pool = pool.keys(l);
            const auto &v_pool = pool.values(l);

            if (!valid_tensor_1d(attn_norm, _device_id, meta.dtype, meta.hs) ||
                !valid_tensor_2d(qw, _device_id, meta.dtype, q_width, meta.hs) ||
                !valid_tensor_2d(kw, _device_id, meta.dtype, kv_width, meta.hs) ||
                !valid_tensor_2d(vw, _device_id, meta.dtype, kv_width, meta.hs) ||
                !valid_tensor_2d(ow, _device_id, meta.dtype, meta.hs, q_width) ||
                !valid_tensor_1d(mlp_norm, _device_id, meta.dtype, meta.hs) ||
                !valid_tensor_2d(gate_w, _device_id, meta.dtype, meta.di, meta.hs) ||
                !valid_tensor_2d(up_w, _device_id, meta.dtype, meta.di, meta.hs) ||
                !valid_tensor_2d(down_w, _device_id, meta.dtype, meta.hs, meta.di)) {
                return false;
            }
            if (!valid_kv_pool_tensor(k_pool, _device_id, meta.dtype) ||
                !valid_kv_pool_tensor(v_pool, _device_id, meta.dtype)) {
                return false;
            }

            auto packed_w = Tensor::joinRows({qw, kw, vw});
            if (!packed_w || packed_w->ndim() != 2 || packed_w->shape()[0] != qkv_width ||
                packed_w->shape()[1] != meta.hs) {
                return false;
            }
            tensor_t packed_b;
            if (qb || kb || vb) {
                if (!valid_tensor_1d(qb, _device_id, meta.dtype, q_width) ||
                    !valid_tensor_1d(kb, _device_id, meta.dtype, kv_width) ||
                    !valid_tensor_1d(vb, _device_id, meta.dtype, kv_width)) {
                    return false;
                }
                packed_b = Tensor::joinRows({qb, kb, vb});
                if (!packed_b || packed_b->ndim() != 1 || packed_b->shape()[0] != qkv_width) {
                    return false;
                }
            }

            packed_qkv_weights.push_back(packed_w);
            packed_qkv_biases.push_back(packed_b);
            packed_mlp_weights.push_back(Tensor::joinRows({gate_w, up_w}));

            signature.push_back(reinterpret_cast<uintptr_t>(attn_norm->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(qw->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(kw->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(vw->data()));
            signature.push_back(qb ? reinterpret_cast<uintptr_t>(qb->data()) : 0);
            signature.push_back(kb ? reinterpret_cast<uintptr_t>(kb->data()) : 0);
            signature.push_back(vb ? reinterpret_cast<uintptr_t>(vb->data()) : 0);
            signature.push_back(reinterpret_cast<uintptr_t>(ow->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(mlp_norm->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(gate_w->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(up_w->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(down_w->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(k_pool->data()));
            signature.push_back(reinterpret_cast<uintptr_t>(v_pool->data()));
        }
        return true;
    }

    void allocate_page_buffers(size_t num_pages) {
        if (_h_page_ids) {
            cudaFreeHost(_h_page_ids);
            _h_page_ids = nullptr;
            _h_page_ids_dev = nullptr;
        }
        if (_use_mapped_host) {
            CUDA_CHECK(cudaHostAlloc(&_h_page_ids, num_pages * sizeof(int32_t), cudaHostAllocMapped));
            CUDA_CHECK(cudaHostGetDevicePointer(&_h_page_ids_dev, _h_page_ids, 0));
        } else {
            CUDA_CHECK(cudaMallocHost(&_h_page_ids, num_pages * sizeof(int32_t)));
        }
        _d_page_ids = Tensor::create({num_pages}, WGINFER_DTYPE_I32, WGINFER_DEVICE_NVIDIA, _device_id);
        _pool_pages_capacity = num_pages;
        _last_request_id = 0;
        _last_uploaded_pages = 0;
    }

    void allocate_resources(const ModelMeta &meta, const KVPagePool &pool) {
        int can_map = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, _device_id));
        _use_mapped_host = (can_map != 0);

        int sm_count = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, _device_id));
        const size_t target_splits = (static_cast<size_t>(std::max(sm_count, 1)) * 6) / std::max<size_t>(1, meta.nkvh);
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
        allocate_page_buffers(pool.numPages());

        const size_t q_width = meta.nh * meta.dh;
        const size_t kv_width = meta.nkvh * meta.dh;
        _d_x = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_x_norm = Tensor::create({1, meta.hs}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_qkv_2d = Tensor::create({1, q_width + 2 * kv_width}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_q_rope = Tensor::create({1, meta.nh, meta.dh}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_attn_out = Tensor::create({1, meta.nh, meta.dh}, meta.dtype, WGINFER_DEVICE_NVIDIA, _device_id);
        _d_attn_out_flat = _d_attn_out->view({1, q_width});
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
        _d_partials = Tensor::create({meta.nh, _max_decode_splits, meta.dh + 2}, WGINFER_DTYPE_F32,
                                     WGINFER_DEVICE_NVIDIA, _device_id);
        _buffers_ready = true;
    }

    void upload_page_table(const KVPageTable &pages, uint64_t request_id, uint64_t request_epoch) {
        const auto &ids = pages.ids();
        const size_t n_pages = ids.size();
        if (n_pages == 0) {
            _last_request_id = request_id;
            _last_request_epoch = request_epoch;
            _last_uploaded_pages = 0;
            return;
        }
        size_t start_idx = 0;
        if (_last_request_id == request_id && _last_request_epoch == request_epoch &&
            n_pages >= _last_uploaded_pages) {
            start_idx = _last_uploaded_pages;
        }
        if (start_idx < n_pages) {
            const size_t count = n_pages - start_idx;
            std::memcpy(_h_page_ids + start_idx, ids.data() + start_idx, count * sizeof(int32_t));
            auto *dst = reinterpret_cast<int32_t *>(_d_page_ids->data()) + start_idx;
            if (_use_mapped_host) {
                std::atomic_thread_fence(std::memory_order_release);
                constexpr size_t kThreads = 128;
                copy_page_ids_kernel<<<CEIL(count, kThreads), kThreads, 0, _stream>>>(
                    dst, _h_page_ids_dev + start_idx, count);
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemcpyAsync(dst, _h_page_ids + start_idx, count * sizeof(int32_t),
                                           cudaMemcpyHostToDevice, _stream));
            }
        }
        _last_request_id = request_id;
        _last_request_epoch = request_epoch;
        _last_uploaded_pages = n_pages;
    }

    void enqueue_decode_ops(
        const ModelMeta &meta,
        const ModelWeights &weights,
        const KVPagePool &pool,
        const std::vector<tensor_t> &packed_qkv_weights,
        const std::vector<tensor_t> &packed_qkv_biases,
        const std::vector<tensor_t> &packed_mlp_weights,
        wginferStream_t stream) const {
        const auto *d_meta = reinterpret_cast<const DecodeStepMeta *>(_d_meta->data());
        const auto *d_pages = reinterpret_cast<const int32_t *>(_d_page_ids->data());
        auto *partials = reinterpret_cast<float *>(_d_partials->data());
        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(meta.dh));

        ops::nvidia::embedding(_d_x->data(), reinterpret_cast<const std::byte *>(&d_meta->token_id),
                               weights.in_embed->data(), meta.dtype, 1, meta.hs, stream);

        ops::nvidia::rms_norm(_d_x_norm->data(), _d_x->data(), weights.attn_norm_w[0]->data(),
                              meta.dtype, 1, meta.hs, meta.epsilon, stream);

        for (size_t l = 0; l < meta.nlayer; ++l) {
            ops::linear(_d_qkv_2d, _d_x_norm, packed_qkv_weights[l], nullptr, stream);

            ops::nvidia::split_qkv_rope_decode(
                _d_q_rope->data(), pool.keys(l)->data(), pool.values(l)->data(), _d_qkv_2d->data(),
                &d_meta->pos_id, &d_meta->write_row, meta.dtype, meta.nh, meta.nkvh, meta.dh,
                meta.theta, stream, packed_qkv_biases[l] ? packed_qkv_biases[l]->data() : nullptr);

            ops::nvidia::paged_decode_attention_device(
                _d_attn_out->data(), _d_q_rope->data(), pool.keys(l)->data(), pool.values(l)->data(),
                partials, meta.dtype, meta.nh, meta.nkvh, meta.dh, meta.dh, &d_meta->total_len,
                attn_scale, d_pages, pool.pageSize(), _max_decode_splits, stream);

            ops::linear(_d_attn_proj, _d_attn_out_flat, weights.attn_o_w[l], nullptr, stream);
            ops::nvidia::fused_add_rms_norm(_d_x_norm->data(), _d_x->data(), _d_attn_proj->data(),
                                            weights.mlp_norm_w[l]->data(), meta.dtype, 1, meta.hs,
                                            meta.epsilon, stream);

            if (packed_mlp_weights[l]) {
                ops::linear(_d_gate_up, _d_x_norm, packed_mlp_weights[l], nullptr, stream);
                ops::nvidia::swiglu(_d_gate->data(), _d_gate_up->data(),
                                    _d_gate_up->data() + meta.di * _d_gate->elementSize(),
                                    meta.dtype, meta.di, stream);
            } else {
                ops::linear(_d_gate, _d_x_norm, weights.mlp_gate_w[l], nullptr, stream);
                ops::linear(_d_up, _d_x_norm, weights.mlp_up_w[l], nullptr, stream);
                ops::nvidia::swiglu(_d_gate->data(), _d_gate->data(), _d_up->data(), meta.dtype, meta.di, stream);
            }
            ops::linear(_d_mlp_out, _d_gate, weights.mlp_down_w[l], nullptr, stream);
            const auto &next_norm = (l + 1 < meta.nlayer) ? weights.attn_norm_w[l + 1] : weights.out_norm_w;
            ops::nvidia::fused_add_rms_norm(_d_x_norm->data(), _d_x->data(), _d_mlp_out->data(),
                                            next_norm->data(), meta.dtype, 1, meta.hs,
                                            meta.epsilon, stream);
        }

        ops::linear(_d_logits, _d_x_norm, weights.out_embed, nullptr, stream);
        int64_t *max_idx_out = _use_mapped_host ? _h_token_dev : reinterpret_cast<int64_t *>(_d_max_idx->data());
        ops::nvidia::argmax(max_idx_out, _d_max_val->data(),
                            _d_logits->data(), meta.dtype, meta.voc, stream, _d_argmax_ws->data());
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
        _last_request_id = 0;
        _last_uploaded_pages = 0;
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
        if (_h_page_ids) {
            cudaFreeHost(_h_page_ids);
            _h_page_ids = nullptr;
            _h_page_ids_dev = nullptr;
        }
        _d_meta.reset();
        _d_page_ids.reset();
        _d_x.reset();
        _d_x_norm.reset();
        _d_qkv_2d.reset();
        _d_q_rope.reset();
        _d_attn_out.reset();
        _d_attn_out_flat.reset();
        _d_attn_proj.reset();
        _d_gate.reset();
        _d_up.reset();
        _d_gate_up.reset();
        _d_mlp_out.reset();
        _d_logits.reset();
        _d_max_idx.reset();
        _d_max_val.reset();
        _d_argmax_ws.reset();
        _d_partials.reset();
        if (switched && previous >= 0) {
            cudaSetDevice(previous);
        }
    }

    int _device_id;
    cudaStream_t _stream = nullptr;
    cudaEvent_t _sync_event = nullptr;
    cudaGraphExec_t _exec = nullptr;
    bool _buffers_ready = false;
    bool _warmed_up = false;
    bool _use_mapped_host = false;

    DecodeStepMeta *_h_meta = nullptr;
    DecodeStepMeta *_h_meta_dev = nullptr;
    int64_t *_h_token = nullptr;
    int64_t *_h_token_dev = nullptr;
    int32_t *_h_page_ids = nullptr;
    int32_t *_h_page_ids_dev = nullptr;
    size_t _pool_pages_capacity = 0;
    size_t _max_decode_splits = kMaxDecodeSplits;

    tensor_t _d_meta;
    tensor_t _d_page_ids;
    tensor_t _d_x;
    tensor_t _d_x_norm;
    tensor_t _d_qkv_2d;
    tensor_t _d_q_rope;
    tensor_t _d_attn_out;
    tensor_t _d_attn_out_flat;
    tensor_t _d_attn_proj;
    tensor_t _d_gate;
    tensor_t _d_up;
    tensor_t _d_gate_up;
    tensor_t _d_mlp_out;
    tensor_t _d_logits;
    tensor_t _d_max_idx;
    tensor_t _d_max_val;
    tensor_t _d_argmax_ws;
    tensor_t _d_partials;

    std::vector<uintptr_t> _captured_sig;
    uint64_t _last_request_id = 0;
    uint64_t _last_request_epoch = 0;
    size_t _last_uploaded_pages = 0;
};

} // namespace

std::unique_ptr<DecodeGraph> create_nvidia_decode_graph(int device_id) {
    return std::make_unique<NvidiaDecodeGraph>(device_id);
}

} // namespace wginfer::models::qwen2
