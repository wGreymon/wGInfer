import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import torch
from test_utils import random_tensor, zero_tensor, check_equal, benchmark
from wginfer.core import Ops


def torch_self_attention(attn_val, query, key, value, scale):
    query = query.transpose(-2, -3)
    key = key.transpose(-2, -3)
    value = value.transpose(-2, -3)
    L, S = query.size(-2), key.size(-2)
    attn_bias = torch.zeros(L, S, dtype=query.dtype, device=query.device)

    temp_mask = torch.ones(L, S, dtype=torch.bool, device=query.device).tril(diagonal=S-L)
    attn_bias.masked_fill_(temp_mask.logical_not(), float("-inf"))
    attn_bias.to(query.dtype)

    key = key.repeat_interleave(query.size(-3) // key.size(-3), -3)
    value = value.repeat_interleave(query.size(-3) // value.size(-3), -3)

    attn_weight = query @ key.transpose(-2, -1) * scale
    attn_weight += attn_bias
    attn_weight = torch.softmax(attn_weight, dim=-1)
    if L > S:
        attn_weight[..., : L - S, :] = 0  # These queries have no visible key.
    attn_val.copy_((attn_weight @ value).transpose(-2, -3))


def test_op_self_attention(
    qlen,
    kvlen,
    nh,
    nkvh,
    hd,
    dtype_name="f32",
    atol=1e-5,
    rtol=1e-5,
    device_name="cpu",
    profile=False,
    value_dim=None,
):
    if value_dim is None:
        value_dim = hd
    print(
        f"   qlen={qlen} kvlen={kvlen} nh={nh} nkvh={nkvh} hd={hd} dv={value_dim} dtype <{dtype_name}>"
    )
    q, q_ = random_tensor((qlen, nh, hd), dtype_name, device_name)
    k, k_ = random_tensor((kvlen, nkvh, hd), dtype_name, device_name)
    v, v_ = random_tensor((kvlen, nkvh, value_dim), dtype_name, device_name)
    scale = 1.0 / (hd**0.5)

    attn_val, attn_val_ = random_tensor((qlen, nh, value_dim), dtype_name, device_name)
    torch_self_attention(attn_val, q, k, v, scale)
    Ops.self_attention(attn_val_, q_, k_, v_, scale)
    assert check_equal(attn_val_, attn_val, atol=atol, rtol=rtol)

    if profile:
        benchmark(
            lambda: torch_self_attention(attn_val, q, k, v, scale),
            lambda: Ops.self_attention(attn_val_, q_, k_, v_, scale),
            device_name,
        )


def test_cuda_causal_boundary(qlen, kvlen, dtype_name):
    _, zeros = zero_tensor((max(qlen, kvlen), 1, 1), dtype_name, "nvidia")
    _, values = zero_tensor((kvlen, 1, 1), dtype_name, "nvidia")
    expected, out = zero_tensor((qlen, 1, 1), dtype_name, "nvidia")

    # Uniform weights over the first n odd numbers give exactly n.
    # An infinite last value must affect only the last query.
    host_values = (2 * torch.arange(kvlen) + 1).to(expected.dtype)
    host_values[-1] = torch.inf
    values.load(host_values.data_ptr())
    Ops.self_attention(out, zeros.slice(0, 0, qlen), zeros.slice(0, 0, kvlen), values, 1.0)

    counts = torch.arange(kvlen - qlen + 1, kvlen + 1, device=expected.device).clamp_min(0)
    expected[:, 0, 0] = counts
    expected[-1] = torch.inf
    assert check_equal(out, expected, strict=True)


def test_cuda_softmax_groups():
    _, query = zero_tensor((1, 1, 1), "f32", "nvidia")
    _, keys = zero_tensor((16, 1, 1), "f32", "nvidia")
    _, values = zero_tensor((16, 1, 1), "f32", "nvidia")
    expected, out = zero_tensor((1, 1, 1), "f32", "nvidia")
    host_keys = torch.full((16,), -17.0, dtype=torch.float32)
    host_keys[0] = 0
    keys.load(host_keys.data_ptr())
    host_values = torch.zeros(16, dtype=torch.float32)
    host_values[0] = 1
    query.load(host_values.data_ptr())
    values.load(host_values.data_ptr())
    Ops.self_attention(out, query, keys, values, 1.0)
    # Adding exp(-17) to 1 rounds to 1. Summing eight such weights first adds three FP32 ULPs.
    expected.fill_(1.0 / (1.0 + 3 * 2**-23))
    assert check_equal(out, expected, strict=True)


def test_cuda_decode_softmax_merge():
    # Only the first and last tiles contribute appreciably. The last has a single key.
    length = 8193
    _, query = zero_tensor((1, 1, 1), "f32", "nvidia")
    _, keys = zero_tensor((length, 1, 1), "f32", "nvidia")
    _, values = zero_tensor((length, 1, 1), "f32", "nvidia")
    expected, out = zero_tensor((1, 1, 1), "f32", "nvidia")
    unit_query = torch.ones(1)
    query.load(unit_query.data_ptr())
    scores = torch.full((length,), -1000.0)
    scores[0], scores[-1] = 999.0, 1000.0
    data = torch.zeros(length)
    data[0], data[-1] = 4.0, -3.0
    keys.load(scores.data_ptr())
    values.load(data.data_ptr())
    Ops.self_attention(out, query, keys, values, 1.0)
    expected.fill_(scores.double().softmax(0).dot(data.double()).item())
    assert check_equal(out, expected, atol=1e-6, rtol=1e-6)


def test_cuda_prefill_causal_boundary(dtype_name, key_dim=32, value_dim=48):
    # Each poisoned value becomes visible at a different position in the query tile.
    qlen, kvlen = 257, 274
    _, zeros = zero_tensor((kvlen, 1, key_dim), dtype_name, "nvidia")
    expected, out = zero_tensor((qlen, 1, value_dim), dtype_name, "nvidia")
    _, values = zero_tensor((kvlen, 1, value_dim), dtype_name, "nvidia")
    host = torch.zeros((kvlen, 1, value_dim), dtype=expected.dtype)
    for column, key in enumerate((32, 63, 64, 257)):
        host[key, 0, column] = torch.inf
        expected[key - (kvlen - qlen):, 0, column] = torch.inf
    values.load(host.data_ptr())
    Ops.self_attention(out, zeros.slice(0, 0, qlen), zeros, values, 1.0)
    assert check_equal(out, expected, strict=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument(
        "--dtype",
        default="auto",
        choices=["auto", "all", "f32", "f16", "bf16"],
        type=str,
        help="dtype set to test. auto: metax->bf16 only, others->all",
    )
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    testShapes = [
        # qlen, kvlen, nh, nkvh, hd, value_dim
        (2, 2, 1, 1, 4, 4),
        (5, 11, 4, 2, 8, 8),
    ]
    if args.device == "nvidia":
        # Value columns span multiple passes through a block, with a partial query tile.
        testShapes.extend([(1, 19, 4, 2, 32, 131), (7, 19, 4, 2, 32, 131)])
        testShapes.append((11, 3, 4, 1, 7, 9))  # Includes fully masked query rows.
        # Exercise the last head feature with partial query and KV tiles.
        testShapes.append((9, 19, 4, 2, 129, 11))
        # One extra value column takes the 16-by-16 tile across the 48 KiB limit.
        testShapes.extend([(17, 33, 4, 2, 128, 246), (17, 33, 4, 2, 128, 247)])
        # Qwen3.5 full-attention shapes (d=256, nhead=8, nkvhead=2): decode & prefill tensor paths.
        testShapes.extend([
            (1, 513, 8, 2, 256, 256),
            (65, 65, 8, 2, 256, 256),
            (260, 300, 8, 2, 256, 256),
        ])
    allDtypePrec = [
        # type, atol, rtol
        ("f32", 1e-5, 1e-5),
        ("f16", 1e-3, 1e-3),
        ("bf16", 1e-2, 1e-2),
    ]

    if args.dtype == "auto":
        testDtypePrec = [("bf16", 1e-2, 1e-2)] if args.device == "metax" else allDtypePrec
    elif args.dtype == "all":
        testDtypePrec = allDtypePrec
    else:
        testDtypePrec = [x for x in allDtypePrec if x[0] == args.dtype]

    print(f"Testing Ops.self_attention on {args.device}")
    for *shape, value_dim in testShapes:
        for dtype_name, atol, rtol in testDtypePrec:
            test_op_self_attention(
                *shape, dtype_name, atol, rtol, args.device, args.profile, value_dim=value_dim
            )

    if args.device == "nvidia":
        for dtype_name, _, _ in testDtypePrec:
            test_cuda_causal_boundary(12, 19, dtype_name)
            test_cuda_causal_boundary(21, 9, dtype_name)
            if dtype_name in ("f16", "bf16"):
                for key_dim, value_dim in ((32, 48), (64, 64), (128, 128), (256, 256)):
                    test_cuda_prefill_causal_boundary(dtype_name, key_dim, value_dim)
        if any(dtype_name == "f32" for dtype_name, _, _ in testDtypePrec):
            test_cuda_softmax_groups()
            test_cuda_decode_softmax_merge()

    print("\033[92mTest passed!\033[0m\n")
