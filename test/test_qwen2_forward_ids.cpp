#include "models/qwen2/model.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>

int main() {
    using wginfer::Tensor;
    using namespace wginfer::models::qwen2;

    // With no decoder blocks and identity embeddings the largest logit on each row is its input ID.
    const ModelMeta meta{WGINFER_DTYPE_F32, 0, 4, 1, 1, 4, 8, 16, 4, 1e-6f, 10000.0f, 3};
    Model model(meta, WGINFER_DEVICE_CPU, 0, 2);
    std::array<float, 16> identity{};
    for (size_t i = 0; i < 4; ++i) {
        identity[i * 4 + i] = 1.0f;
    }
    auto &weights = model.weights();
    weights.in_embed = Tensor::create({4, 4}, meta.dtype);
    weights.in_embed->load(identity.data());
    weights.out_embed = weights.in_embed;
    const std::array<float, 4> ones{1, 1, 1, 1};
    weights.out_norm_w = Tensor::create({4}, meta.dtype);
    weights.out_norm_w->load(ones.data());

    const std::array<int64_t, 6> original{9, 3, 0, 1, 2, 8};
    auto parent = Tensor::create({original.size()}, WGINFER_DTYPE_I64);
    parent->load(original.data());
    int64_t token = 2;
    for (size_t count : {1, 4, 2}) {
        token = model.infer(&token, 1);
        const size_t history = model.kv_cache_stats().cached_tokens;
        const size_t free_pages = model.kv_pool()->freePages();
        auto logits = model.forward(parent->slice(0, 1, count + 1), count, history + count);
        if (model.kv_cache_stats().cached_tokens != history || model.kv_pool()->freePages() != free_pages) {
            std::fputs("Full-logits forward committed temporary KV pages\n", stderr);
            return 1;
        }
        if (std::memcmp(parent->data(), original.data(), parent->numel() * parent->elementSize()) != 0) {
            std::fputs("forward overwrote caller-owned token IDs\n", stderr);
            return 1;
        }
        if (logits->shape() != std::vector<size_t>{count, meta.voc}) {
            std::fputs("forward returned an unexpected logits shape\n", stderr);
            return 1;
        }
        for (size_t i = 0; i < count; ++i) {
            const float *row = reinterpret_cast<const float *>(logits->data()) + i * meta.voc;
            if (std::max_element(row, row + meta.voc) - row != original[i + 1]) {
                std::fputs("forward used the wrong ID for the output row\n", stderr);
                return 1;
            }
        }
    }
}
