#include "kv_cache/page_pool.hpp"
#include "ops/self_attention/op.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>

using namespace wginfer;

static void check(bool condition, const char *message) {
    if (!condition) throw std::runtime_error(message);
}

template <typename T>
static std::vector<T> samples(size_t size, size_t seed) {
    std::vector<T> data(size);
    for (size_t i = 0; i < size; ++i) {
        data[i] = utils::cast<T>(static_cast<float>(static_cast<int>((i * 13 + seed) % 37) - 18) / 20);
    }
    return data;
}

template <typename T>
static std::vector<T> readTensor(const tensor_t &tensor) {
    std::vector<T> data(tensor->numel());
    const auto device = tensor->deviceType();
    device::getRuntimeAPI(device)->memcpy_sync(data.data(), tensor->data(), data.size() * sizeof(T),
                                               device == WGINFER_DEVICE_CPU ? WGINFER_MEMCPY_H2H : WGINFER_MEMCPY_D2H);
    return data;
}

template <typename T>
static void checkAttention(wginferDeviceType_t device, wginferDataType_t dtype, double tolerance,
                           size_t heads, size_t kv_heads, size_t d, size_t dv, size_t page_size, size_t rows = 18) {
    const size_t total = 5 * page_size - 1;
    auto pool = std::make_shared<KVPagePool>(KVCacheSpec{1, kv_heads, d, dv, dtype, device, 0}, page_size, 7);
    KVPageTable a(pool), b(pool);
    KVPageTable::Reservation(&a, page_size).commit();
    KVPageTable::Reservation(&b, page_size).commit();
    KVPageTable::Reservation(&a, total).commit();
    check(!a.contiguous() && pool->freePages() == 1, "expected a fragmented sequence");
    {
        KVPageTable::Reservation uncommitted(&a, total + page_size);
        check(pool->freePages() == 0, "reservation missed a page");
    }
    check(pool->freePages() == 1, "reservation rollback leaked a page");

    const auto query = samples<T>(rows * heads * d, 3);
    const auto keys = samples<T>(total * kv_heads * d, 7);
    const auto values = samples<T>(total * kv_heads * dv, 19);
    auto q = Tensor::create({rows, heads, d}, dtype, device);
    auto out = Tensor::create({rows, heads, dv}, dtype, device);
    q->load(query.data());
    // Fill unused slots too so a bad address cannot pass by reading allocator contents.
    auto guard_k = std::vector<T>(pool->keys(0)->numel(), utils::cast<T>(10));
    auto guard_v = std::vector<T>(pool->values(0)->numel(), utils::cast<T>(20));
    pool->keys(0)->load(guard_k.data());
    pool->values(0)->load(guard_v.data());
    for (const auto &run : a.writeRuns(0, total)) {
        const size_t end = run.physical_row + run.count;
        pool->keys(0)->slice(0, run.physical_row, end)->load(keys.data() + run.input_row * kv_heads * d);
        pool->values(0)->slice(0, run.physical_row, end)->load(values.data() + run.input_row * kv_heads * dv);
    }
    // Check the other request's page, unused tail slots and free pages as well as our own rows.
    auto check_writes = [&](const tensor_t &slab, const std::vector<T> &input, std::vector<T> &expected, size_t width) {
        for (size_t i = 0; i < total; ++i) {
            const size_t physical = static_cast<size_t>(a.ids()[i / page_size]) * page_size + i % page_size;
            std::copy_n(input.data() + i * width, width, expected.data() + physical * width);
        }
        const auto actual = readTensor<T>(slab);
        check(std::memcmp(actual.data(), expected.data(), expected.size() * sizeof(T)) == 0, "KV write touched the wrong slots");
    };
    check_writes(pool->keys(0), keys, guard_k, kv_heads * d);
    check_writes(pool->values(0), values, guard_v, kv_heads * dv);
    const float scale = 1.f / std::sqrt(static_cast<float>(d));
    ops::paged_self_attention(out, q, a, 0, total, scale);
    const auto actual = readTensor<T>(out);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t h = 0; h < heads; ++h) {
            const size_t kh = h * kv_heads / heads;
            std::vector<double> scores(total - rows + i + 1);
            for (size_t j = 0; j < scores.size(); ++j) {
                for (size_t c = 0; c < d; ++c) {
                    scores[j] += utils::cast<double>(query[(i * heads + h) * d + c]) *
                                 utils::cast<double>(keys[(j * kv_heads + kh) * d + c]);
                }
                scores[j] *= scale;
            }
            const double max_score = *std::max_element(scores.begin(), scores.end());
            double sum = 0;
            for (auto &score : scores) {
                score = std::exp(score - max_score);
                sum += score;
            }
            for (size_t c = 0; c < dv; ++c) {
                double expected = 0;
                for (size_t j = 0; j < scores.size(); ++j) {
                    expected += scores[j] * utils::cast<double>(values[(j * kv_heads + kh) * dv + c]) / sum;
                }
                const double observed = utils::cast<double>(actual[(i * heads + h) * dv + c]);
                check(std::abs(observed - expected) < tolerance, "paged attention differs from FP64");
            }
        }
    }
    b.reset();
    a.reset();
    check(pool->freePages() == pool->numPages(), "KV pages were not returned");
}

int main() {
    for (auto device : {WGINFER_DEVICE_CPU, WGINFER_DEVICE_NVIDIA}) {
        if (!device::getRuntimeAPI(device)->get_device_count()) continue;
        for (const auto &shape : {std::array<size_t, 4>{4, 4, 16, 9}, {6, 2, 32, 24}, {4, 1, 128, 247}}) {
            const auto [heads, kv_heads, d, dv] = shape;
            for (size_t page_size : {5, 16}) {
                checkAttention<float>(device, WGINFER_DTYPE_F32, 1e-5, heads, kv_heads, d, dv, page_size);
                checkAttention<fp16_t>(device, WGINFER_DTYPE_F16, 5e-4, heads, kv_heads, d, dv, page_size);
                checkAttention<bf16_t>(device, WGINFER_DTYPE_BF16, 4e-3, heads, kv_heads, d, dv, page_size);
            }
        }
        // Single-query tiles span fragmented pages and end in a partial tile.
        checkAttention<float>(device, WGINFER_DTYPE_F32, 1e-5, 6, 2, 37, 133, 65, 1);
        checkAttention<bf16_t>(device, WGINFER_DTYPE_BF16, 4e-3, 4, 1, 128, 128, 64, 1);
        // Three queries per KV head leave one unpaired head. The final tile has nine keys.
        checkAttention<bf16_t>(device, WGINFER_DTYPE_BF16, 4e-3, 6, 2, 128, 128, 66, 1);
        // Long prefill with cached history, a partial query tile and unequal K/V widths.
        checkAttention<fp16_t>(device, WGINFER_DTYPE_F16, 5e-4, 2, 2, 32, 48, 65, 257);
        checkAttention<bf16_t>(device, WGINFER_DTYPE_BF16, 4e-3, 4, 2, 64, 32, 64, 257);
        // Equal-width prefill shares scattered KV tiles across warps with different causal limits.
        checkAttention<bf16_t>(device, WGINFER_DTYPE_BF16, 4e-3, 6, 2, 64, 64, 67, 257);
    }
}
