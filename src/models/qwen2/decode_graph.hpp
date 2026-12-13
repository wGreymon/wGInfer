#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace wginfer {
class KVPagePool;
class KVPageTable;
} // namespace wginfer

namespace wginfer::models::qwen2 {

struct ModelMeta;
struct ModelWeights;

class DecodeGraph {
public:
    virtual ~DecodeGraph() = default;

    // Attempt a single-token greedy decode step using a persistent CUDA Graph.
    // Returns std::nullopt if the graph path is unavailable or validation falls back to eager.
    virtual std::optional<int64_t> try_infer_greedy(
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
        bool &need_sync_from_default) = 0;

    virtual void invalidate() = 0;
};

#ifdef ENABLE_NVIDIA_API
std::unique_ptr<DecodeGraph> create_nvidia_decode_graph(int device_id);
#endif

} // namespace wginfer::models::qwen2
