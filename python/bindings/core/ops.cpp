#include "core.hpp"

#include "ops/add/op.hpp"
#include "ops/argmax/op.hpp"
#include "ops/embedding/op.hpp"
#include "ops/causal_conv1d/op.hpp"
#include "ops/gated_rms_norm/op.hpp"
#include "ops/linear/op.hpp"
#include "ops/linear_attention/op.hpp"
#include "ops/rearrange/op.hpp"
#include "ops/rms_norm/op.hpp"
#include "ops/rope/op.hpp"
#include "ops/self_attention/op.hpp"
#include "ops/swiglu/op.hpp"

#include <stdexcept>
#include <string>

namespace wginfer::pybind {

namespace {

const wginfer::tensor_t &require_tensor(const std::shared_ptr<PyTensor> &tensor, const char *name) {
    if (!tensor) {
        throw std::invalid_argument(std::string(name) + " must not be None");
    }
    return tensor->tensor();
}

} // namespace

void PyOps::add(
    const std::shared_ptr<PyTensor> &c,
    const std::shared_ptr<PyTensor> &a,
    const std::shared_ptr<PyTensor> &b,
    std::uintptr_t stream) {
    wginfer::ops::add(
        require_tensor(c, "c"),
        require_tensor(a, "a"),
        require_tensor(b, "b"),
        reinterpret_cast<wginferStream_t>(stream));
}

void PyOps::argmax(
    const std::shared_ptr<PyTensor> &max_idx,
    const std::shared_ptr<PyTensor> &max_val,
    const std::shared_ptr<PyTensor> &vals) {
    wginfer::ops::argmax(
        require_tensor(max_idx, "max_idx"),
        require_tensor(max_val, "max_val"),
        require_tensor(vals, "vals"));
}

void PyOps::embedding(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &index,
    const std::shared_ptr<PyTensor> &weight) {
    wginfer::ops::embedding(
        require_tensor(out, "out"),
        require_tensor(index, "index"),
        require_tensor(weight, "weight"));
}

void PyOps::linear(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    const std::shared_ptr<PyTensor> &weight,
    const std::shared_ptr<PyTensor> &bias,
    std::uintptr_t stream) {
    wginfer::ops::linear(
        require_tensor(out, "out"),
        require_tensor(inp, "inp"),
        require_tensor(weight, "weight"),
        bias ? bias->tensor() : nullptr,
        reinterpret_cast<wginferStream_t>(stream));
}

void PyOps::linear_attention(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &q,
    const std::shared_ptr<PyTensor> &k,
    const std::shared_ptr<PyTensor> &v,
    const std::shared_ptr<PyTensor> &g,
    const std::shared_ptr<PyTensor> &beta,
    const std::shared_ptr<PyTensor> &initial_state,
    const std::shared_ptr<PyTensor> &final_state) {
    wginfer::ops::linear_attention(
        require_tensor(out, "out"),
        require_tensor(q, "q"),
        require_tensor(k, "k"),
        require_tensor(v, "v"),
        require_tensor(g, "g"),
        require_tensor(beta, "beta"),
        initial_state ? initial_state->tensor() : nullptr,
        final_state ? final_state->tensor() : nullptr);
}

void PyOps::causal_conv1d(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    const std::shared_ptr<PyTensor> &weight) {
    wginfer::ops::causal_conv1d(
        require_tensor(out, "out"),
        require_tensor(inp, "inp"),
        require_tensor(weight, "weight"));
}

void PyOps::gated_rms_norm(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    const std::shared_ptr<PyTensor> &gate,
    const std::shared_ptr<PyTensor> &weight,
    float eps) {
    wginfer::ops::gated_rms_norm(
        require_tensor(out, "out"),
        require_tensor(inp, "inp"),
        require_tensor(gate, "gate"),
        require_tensor(weight, "weight"),
        eps);
}

void PyOps::rearrange(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    std::uintptr_t stream) {
    wginfer::ops::rearrange(
        *require_tensor(out, "out"),
        *require_tensor(inp, "inp"),
        reinterpret_cast<wginferStream_t>(stream));
}

void PyOps::rms_norm(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    const std::shared_ptr<PyTensor> &weight,
    float eps) {
    wginfer::ops::rms_norm(
        require_tensor(out, "out"),
        require_tensor(inp, "inp"),
        require_tensor(weight, "weight"),
        eps);
}

void PyOps::rope(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &inp,
    const std::shared_ptr<PyTensor> &pos_ids,
    float theta) {
    wginfer::ops::rope(
        require_tensor(out, "out"),
        require_tensor(inp, "inp"),
        require_tensor(pos_ids, "pos_ids"),
        theta);
}

void PyOps::self_attention(
    const std::shared_ptr<PyTensor> &attn_val,
    const std::shared_ptr<PyTensor> &q,
    const std::shared_ptr<PyTensor> &k,
    const std::shared_ptr<PyTensor> &v,
    float scale) {
    wginfer::ops::self_attention(
        require_tensor(attn_val, "attn_val"),
        require_tensor(q, "q"),
        require_tensor(k, "k"),
        require_tensor(v, "v"),
        scale);
}

void PyOps::swiglu(
    const std::shared_ptr<PyTensor> &out,
    const std::shared_ptr<PyTensor> &gate,
    const std::shared_ptr<PyTensor> &up) {
    wginfer::ops::swiglu(
        require_tensor(out, "out"),
        require_tensor(gate, "gate"),
        require_tensor(up, "up"));
}

} // namespace wginfer::pybind
