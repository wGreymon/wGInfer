#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace wginfer {
class Tensor;
using tensor_t = std::shared_ptr<Tensor>;
} // namespace wginfer

namespace wginfer::models::qwen3_5 {

enum class LayerType;
struct ModelMeta;
struct ModelWeights;

class DecodeGraph {
public:
    virtual ~DecodeGraph() = default;

    // Attempt a single-token greedy decode step using a persistent CUDA Graph.
    // Returns std::nullopt if the graph path is unavailable or validation falls back to eager.
    virtual std::optional<int64_t> try_infer_greedy(
        const ModelMeta &meta,
        const std::vector<LayerType> &layer_types,
        const ModelWeights &weights,
        const std::vector<tensor_t> &full_k_cache,
        const std::vector<tensor_t> &full_v_cache,
        const std::vector<tensor_t> &linear_recurrent_state,
        const std::vector<tensor_t> &linear_qkv_history_gpu,
        int64_t token_id,
        size_t start_pos,
        int64_t rope_pos,
        bool &need_sync_from_default) = 0;

    virtual void invalidate() = 0;
};

#ifdef ENABLE_NVIDIA_API
std::unique_ptr<DecodeGraph> create_nvidia_decode_graph(int device_id);
#endif

} // namespace wginfer::models::qwen3_5
