#include "kv_cache/page_pool.hpp"
#include "ops/argmax/op.hpp"
#include "ops/rope/op.hpp"
#include "ops/self_attention/op.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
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

    // Tests for batched paged KV scatter RoPE, batched paged decode attention, and batched row argmax.
    auto checkBatchedRopePaged = [&](wginferDeviceType_t device, auto tag, wginferDataType_t dtype,
                                     size_t q_heads, size_t kv_heads, size_t dim) {
        using T = decltype(tag);
        const size_t rows = 5;
        const size_t total_slots = 16;
        const float theta = 10000.0f;
        const auto packed_host = samples<T>(rows * (q_heads + 2 * kv_heads) * dim, 11);
        const std::vector<int64_t> pos_host = {0, 7, 13, 2, 31};
        const std::vector<int64_t> slot_host = {14, 3, 9, 0, 15};

        auto packed = Tensor::create({rows, q_heads + 2 * kv_heads, dim}, dtype, device);
        auto pos = Tensor::create({rows}, WGINFER_DTYPE_I64, device);
        auto slots = Tensor::create({rows}, WGINFER_DTYPE_I64, device);
        packed->load(packed_host.data());
        pos->load(pos_host.data());
        slots->load(slot_host.data());

        auto q_ref = Tensor::create({rows, q_heads, dim}, dtype, device);
        auto k_ref = Tensor::create({rows, kv_heads, dim}, dtype, device);
        auto v_ref = Tensor::create({rows, kv_heads, dim}, dtype, device);
        ops::split_qkv_rope(q_ref, k_ref, v_ref, packed, pos, theta);

        auto q_out = Tensor::create({rows, q_heads, dim}, dtype, device);
        const std::vector<T> guard_k(total_slots * kv_heads * dim, utils::cast<T>(12.0f));
        const std::vector<T> guard_v(total_slots * kv_heads * dim, utils::cast<T>(-7.0f));
        auto k_cache = Tensor::create({total_slots, kv_heads, dim}, dtype, device);
        auto v_cache = Tensor::create({total_slots, kv_heads, dim}, dtype, device);
        k_cache->load(guard_k.data());
        v_cache->load(guard_v.data());
        ops::split_qkv_rope_paged(q_out, k_cache, v_cache, packed, pos, slots, theta);

        check(std::memcmp(readTensor<T>(q_out).data(), readTensor<T>(q_ref).data(),
                          rows * q_heads * dim * sizeof(T)) == 0,
              "split_qkv_rope_paged Q mismatch");
        auto expected_k = guard_k;
        auto expected_v = guard_v;
        const auto k_ref_h = readTensor<T>(k_ref);
        const auto v_ref_h = readTensor<T>(v_ref);
        const size_t width = kv_heads * dim;
        for (size_t t = 0; t < rows; ++t) {
            const size_t s = static_cast<size_t>(slot_host[t]);
            std::copy_n(k_ref_h.data() + t * width, width, expected_k.data() + s * width);
            std::copy_n(v_ref_h.data() + t * width, width, expected_v.data() + s * width);
        }
        check(std::memcmp(readTensor<T>(k_cache).data(), expected_k.data(), expected_k.size() * sizeof(T)) == 0,
              "split_qkv_rope_paged K cache mismatch");
        check(std::memcmp(readTensor<T>(v_cache).data(), expected_v.data(), expected_v.size() * sizeof(T)) == 0,
              "split_qkv_rope_paged V cache mismatch");
    };

    auto checkBatchedDecode = [&](wginferDeviceType_t device, auto tag, wginferDataType_t dtype, double tol,
                                  size_t heads, size_t kv_heads, size_t d, size_t dv, size_t page_size,
                                  const std::vector<int32_t> &lens) {
        using T = decltype(tag);
        const size_t batch = lens.size();
        const int32_t max_len = *std::max_element(lens.begin(), lens.end());
        const size_t max_pages = (static_cast<size_t>(max_len) + page_size - 1) / page_size;
        size_t total_pages = 0;
        for (int32_t len : lens) total_pages += (static_cast<size_t>(len) + page_size - 1) / page_size;
        const size_t pool_pages = total_pages + 3;
        const size_t total_slots = pool_pages * page_size;

        std::vector<int32_t> page_order(pool_pages);
        for (size_t i = 0; i < pool_pages; ++i) page_order[i] = static_cast<int32_t>((i * 5 + 1) % pool_pages);
        std::vector<int32_t> pt_host(batch * max_pages, -1);
        size_t cursor = 0;
        for (size_t b = 0; b < batch; ++b) {
            const size_t needed = (static_cast<size_t>(lens[b]) + page_size - 1) / page_size;
            for (size_t p = 0; p < needed; ++p) pt_host[b * max_pages + p] = page_order[cursor++];
        }

        const auto q_host = samples<T>(batch * heads * d, 13);
        const auto k_host = samples<T>(total_slots * kv_heads * d, 29);
        const auto v_host = samples<T>(total_slots * kv_heads * dv, 41);

        auto q = Tensor::create({batch, heads, d}, dtype, device);
        auto out = Tensor::create({batch, heads, dv}, dtype, device);
        auto kc = Tensor::create({total_slots, kv_heads, d}, dtype, device);
        auto vc = Tensor::create({total_slots, kv_heads, dv}, dtype, device);
        auto pt = Tensor::create({batch, max_pages}, WGINFER_DTYPE_I32, device);
        auto tl = Tensor::create({batch}, WGINFER_DTYPE_I32, device);
        q->load(q_host.data());
        kc->load(k_host.data());
        vc->load(v_host.data());
        pt->load(pt_host.data());
        tl->load(lens.data());

        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        ops::batched_paged_decode_attention(out, q, kc, vc, pt, tl, page_size, static_cast<size_t>(max_len), scale);
        const auto actual = readTensor<T>(out);

        for (size_t b = 0; b < batch; ++b) {
            const size_t len = static_cast<size_t>(lens[b]);
            for (size_t h = 0; h < heads; ++h) {
                const size_t kh = h * kv_heads / heads;
                std::vector<double> scores(len);
                for (size_t t = 0; t < len; ++t) {
                    const size_t phys = static_cast<size_t>(pt_host[b * max_pages + t / page_size]) * page_size +
                                        (t % page_size);
                    for (size_t c = 0; c < d; ++c) {
                        scores[t] += utils::cast<double>(q_host[(b * heads + h) * d + c]) *
                                     utils::cast<double>(k_host[(phys * kv_heads + kh) * d + c]);
                    }
                    scores[t] *= scale;
                }
                const double max_s = *std::max_element(scores.begin(), scores.end());
                double sum = 0.0;
                for (auto &s : scores) {
                    s = std::exp(s - max_s);
                    sum += s;
                }
                for (size_t c = 0; c < dv; ++c) {
                    double expected = 0.0;
                    for (size_t t = 0; t < len; ++t) {
                        const size_t phys = static_cast<size_t>(pt_host[b * max_pages + t / page_size]) * page_size +
                                            (t % page_size);
                        expected += (scores[t] / sum) * utils::cast<double>(v_host[(phys * kv_heads + kh) * dv + c]);
                    }
                    const double obs = utils::cast<double>(actual[(b * heads + h) * dv + c]);
                    check(std::abs(obs - expected) < tol, "batched_paged_decode_attention differs from FP64");
                }
            }
        }
    };

    auto checkArgmaxRows = [&](wginferDeviceType_t device, auto tag, wginferDataType_t dtype, size_t rows, size_t cols) {
        using T = decltype(tag);
        std::vector<T> vals_host(rows * cols);
        for (size_t r = 0; r < rows; ++r) {
            for (size_t c = 0; c < cols; ++c) {
                vals_host[r * cols + c] = utils::cast<T>(static_cast<float>((c * 17 + r * 31) % 23) - 10.0f);
            }
            if (r == rows - 1 && cols >= 4) {
                // Force an all -inf row to verify consistent tie-breaking.
                for (size_t c = 0; c < cols; ++c) vals_host[r * cols + c] = utils::cast<T>(-std::numeric_limits<float>::infinity());
            }
        }
        auto vals = Tensor::create({rows, cols}, dtype, device);
        auto out_idx = Tensor::create({rows}, WGINFER_DTYPE_I64, device);
        auto out_val = Tensor::create({rows}, dtype, device);
        vals->load(vals_host.data());
        ops::argmax_rows(out_idx, out_val, vals);
        const auto obs_idx = readTensor<int64_t>(out_idx);
        const auto obs_val = readTensor<T>(out_val);
        for (size_t r = 0; r < rows; ++r) {
            int64_t exp_idx = 0;
            float exp_val = utils::cast<float>(vals_host[r * cols]);
            for (size_t c = 1; c < cols; ++c) {
                const float cur = utils::cast<float>(vals_host[r * cols + c]);
                if (cur > exp_val) {
                    exp_val = cur;
                    exp_idx = static_cast<int64_t>(c);
                }
            }
            check(obs_idx[r] == exp_idx, "argmax_rows index mismatch");
            check(utils::cast<float>(obs_val[r]) == exp_val, "argmax_rows value mismatch");
        }
    };

    for (auto device : {WGINFER_DEVICE_CPU, WGINFER_DEVICE_NVIDIA}) {
        if (!device::getRuntimeAPI(device)->get_device_count()) continue;
        checkBatchedRopePaged(device, float{}, WGINFER_DTYPE_F32, 4, 2, 64);
        checkBatchedRopePaged(device, fp16_t{}, WGINFER_DTYPE_F16, 6, 2, 128);
        checkBatchedRopePaged(device, bf16_t{}, WGINFER_DTYPE_BF16, 4, 2, 64);

        for (const auto &lens : {std::vector<int32_t>{17}, std::vector<int32_t>{1, 17},
                                 std::vector<int32_t>{1, 17, 65, 300},
                                 std::vector<int32_t>{7, 13, 33, 64, 5, 19, 129, 25}}) {
            checkBatchedDecode(device, float{}, WGINFER_DTYPE_F32, 1e-5, 4, 2, 32, 24, 5, lens);
            checkBatchedDecode(device, bf16_t{}, WGINFER_DTYPE_BF16, 4e-3, 4, 2, 64, 64, 16, lens);
            checkBatchedDecode(device, fp16_t{}, WGINFER_DTYPE_F16, 1e-3, 6, 2, 128, 128, 16, lens);
        }

        for (size_t rows : {size_t{1}, size_t{4}, size_t{16}}) {
            checkArgmaxRows(device, float{}, WGINFER_DTYPE_F32, rows, 300);
            checkArgmaxRows(device, fp16_t{}, WGINFER_DTYPE_F16, rows, 513);
            checkArgmaxRows(device, bf16_t{}, WGINFER_DTYPE_BF16, rows, 1024);
        }
    }
}
