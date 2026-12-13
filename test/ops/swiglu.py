import sys
import os
from unittest import TestCase

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import torch
from test_utils import (random_tensor, check_equal, benchmark, torch_dtype, wginfer_device,
                        wginfer_dtype, wginfer_to_host_memcpy_kind)
from wginfer.core import DataType, Ops, RuntimeAPI, Tensor


def torch_swiglu(out, gate, up):
    torch.mul(up, gate / (1 + torch.exp(-gate.float()).to(out.dtype)), out=out)


def check_aliases(dtype_name, device_name, atol, rtol):
    device = wginfer_device(device_name)
    dtype = wginfer_dtype(dtype_name)
    host = torch.linspace(-2.5, 2.5, 27).to(torch_dtype(dtype_name))
    base = Tensor(host.shape, dtype=dtype, device=device)
    api = RuntimeAPI(device)
    separate = Tensor((2, 4), dtype=dtype, device=device)

    def view(start):
        return base.slice(0, start, start + 8).view(2, 4)

    def read(tensor):
        result = torch.empty(tensor.shape(), dtype=host.dtype)
        api.memcpy_sync(result.data_ptr(), tensor.data_ptr(), result.nbytes,
                        wginfer_to_host_memcpy_kind(device))
        return result

    # Exact gate, exact up, all three equal, adjacent, overlapping read-only inputs.
    for dst, gate, up in [(1, 1, 9), (9, 1, 9), (9, 9, 9), (17, 1, 9), (17, 3, 5)]:
        base.load(host.data_ptr())
        Ops.swiglu(separate, view(gate), view(up))
        reference = read(separate).flatten()
        expected = torch.nn.functional.silu(host[gate:gate + 8].float()) * host[up:up + 8].float()
        torch.testing.assert_close(reference, expected.to(host.dtype), atol=atol, rtol=rtol)
        Ops.swiglu(view(dst), view(gate), view(up))
        expected_parent = host.clone()
        expected_parent[dst:dst + 8] = reference
        assert torch.equal(read(base), expected_parent)

    base.load(host.data_ptr())
    for dst, gate, up in [(2, 1, 17), (1, 17, 2), (9, 9, 10), (9, 8, 9)]:
        with TestCase().assertRaisesRegex(ValueError, "partially overlaps"):
            Ops.swiglu(view(dst), view(gate), view(up))
        assert torch.equal(read(base), host)


def check_empty(device_name):
    device = wginfer_device(device_name)
    for shape in ((0, 4), (2, 0)):
        for dtype in (DataType.F32, DataType.F16, DataType.BF16):
            empty = Tensor(shape, dtype=dtype, device=device)
            Ops.swiglu(empty, empty, empty)
    unsupported = Tensor((0, 4), dtype=DataType.I32, device=device)
    with TestCase().assertRaisesRegex(RuntimeError, "Unsupported dtype"):
        Ops.swiglu(unsupported, unsupported, unsupported)


def test_op_swiglu(
    shape,
    dtype_name="f32",
    atol=1e-5,
    rtol=1e-5,
    device_name="cpu",
    profile=False,
):
    print(f"   shape {shape} dtype <{dtype_name}>")
    gate, gate_ = random_tensor(shape, dtype_name, device_name)
    up, up_ = random_tensor(shape, dtype_name, device_name)

    out, out_ = random_tensor(shape, dtype_name, device_name)
    torch_swiglu(out, gate, up)
    Ops.swiglu(out_, gate_, up_)

    assert check_equal(out_, out, atol=atol, rtol=rtol)

    if profile:
        benchmark(
            lambda: torch_swiglu(out, gate, up),
            lambda: Ops.swiglu(out_, gate_, up_),
            device_name,
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    testShapes = [(2, 3), (1, 8960), (512, 4096)]
    testDtypePrec = [
        # type, atol, rtol
        ("f32", 1e-5, 1e-5),
        ("f16", 1e-3, 1e-3),
        ("bf16", 1e-2, 1e-2),
    ]
    print(f"Testing Ops.swiglu on {args.device}")
    for shape in testShapes:
        for dtype_name, atol, rtol in testDtypePrec:
            test_op_swiglu(shape, dtype_name, atol, rtol, args.device, args.profile)
    for dtype_name, atol, rtol in testDtypePrec:
        check_aliases(dtype_name, args.device, atol, rtol)
    check_empty(args.device)

    print("\033[92mTest passed!\033[0m\n")
