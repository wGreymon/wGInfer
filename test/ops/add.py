import sys
import os
from unittest import TestCase

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import torch
from test_utils import (
    benchmark, check_equal, random_tensor, torch_baseline_device,
    torch_dtype, wginfer_device, wginfer_dtype,
)
from wginfer.core import MemcpyKind, Ops, RuntimeAPI, Tensor


def torch_add(ans, a, b):
    torch.add(a, b, out=ans)


def test_op_add(
    shape,
    dtype_name="f32",
    atol=1e-5,
    rtol=1e-5,
    device_name="cpu",
    profile=False,
):
    print(f"   shape {shape} dtype <{dtype_name}>")
    a, a_ = random_tensor(shape, dtype_name, device_name)
    b, b_ = random_tensor(shape, dtype_name, device_name)

    c, c_ = random_tensor(shape, dtype_name, device_name)
    torch_add(c, a, b)
    Ops.add(c_, a_, b_)

    assert check_equal(c_, c, atol=atol, rtol=rtol)

    if profile:
        benchmark(
            lambda: torch_add(c, a, b),
            lambda: Ops.add(c_, a_, b_),
            device_name,
        )


def test_add_slices(device_name, dtype_name):
    device = wginfer_device(device_name)
    dtype = wginfer_dtype(dtype_name)
    empty = Tensor((0,), dtype=dtype, device=device)
    Ops.add(empty, empty, empty)

    width = 4 if dtype_name == "f32" else 2

    def check_slice(length, a_start=4, b_start=4, out_start=4, inplace=False):
        size = length + 12
        a = (torch.arange(size) % 17).to(torch_dtype(dtype_name))
        b = (torch.arange(size) % 13 + 1).to(a.dtype)
        x, y = [Tensor((size,), dtype=dtype, device=device) for _ in range(2)]
        x.load(a.data_ptr())
        y.load(b.data_ptr())
        if inplace:
            out, expected, out_start = x, a.clone(), a_start
        else:
            out = Tensor((size,), dtype=dtype, device=device)
            expected = torch.full_like(a, -64)
            out.load(expected.data_ptr())

        Ops.add(
            out.slice(0, out_start, out_start + length),
            x.slice(0, a_start, a_start + length),
            y.slice(0, b_start, b_start + length),
        )
        expected[out_start:out_start + length] = a[a_start:a_start + length] + b[b_start:b_start + length]
        # Compare the whole parent so writes past either end of the slice are visible.
        assert check_equal(out, expected.to(torch_baseline_device(device_name)), strict=True), (
            dtype_name, length, a_start, b_start, out_start, inplace
        )

    block_elements = 256 * width
    for length in (1, 2, 3, 4, 5, block_elements - 1, block_elements, block_elements + 1):
        check_slice(length)
    check_slice(5, a_start=5)
    check_slice(5, b_start=5)
    check_slice(5, out_start=5)
    check_slice(5, inplace=True)
    check_slice(5, a_start=5, inplace=True)


def test_add_overlapping_views(device_name, dtype_name):
    device = wginfer_device(device_name)
    dtype = wginfer_dtype(dtype_name)
    host = torch.arange(-12, 13).to(torch_dtype(dtype_name))
    expected = host.to(torch_baseline_device(device_name))
    parent = Tensor(host.shape, dtype=dtype, device=device)
    separate = Tensor((8,), dtype=dtype, device=device)

    def view(start):
        return parent.slice(0, start, start + 8)

    # Write to the second input, all three equal, adjacent slices, overlapping read-only inputs.
    for dst, a, b in ((9, 1, 9), (1, 1, 1), (17, 1, 9), (17, 1, 5)):
        parent.load(host.data_ptr())
        values = expected[a:a + 8] + expected[b:b + 8]
        Ops.add(separate, view(a), view(b))
        assert check_equal(separate, values, strict=True)
        Ops.add(view(dst), view(a), view(b))
        after = expected.clone()
        after[dst:dst + 8] = values
        assert check_equal(parent, after, strict=True)

    parent.load(host.data_ptr())
    for dst, a, b in ((2, 1, 17), (1, 17, 2), (9, 9, 10), (9, 8, 9)):
        with TestCase().assertRaisesRegex(ValueError, "partially overlaps"):
            Ops.add(view(dst), view(a), view(b))
        assert check_equal(parent, expected, strict=True)


def test_add_on_stream(device_name, dtype_name):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    with torch.cuda.device(0):
        stream = torch.cuda.Stream()
        a = torch.arange(33, dtype=torch_dtype(dtype_name), pin_memory=True)
        b = torch.full_like(a, 3, pin_memory=True)
        result = torch.zeros_like(a, pin_memory=True)
        size = a.numel() * a.element_size()
        x, y, out = [Tensor(a.shape, dtype=wginfer_dtype(dtype_name), device=device) for _ in range(3)]
        for tensor in (x, y, out):
            tensor.load(result.data_ptr())
        # Complete lazy kernel initialization before testing cross-stream ordering.
        Ops.add(out, x, y)
        api.stream_synchronize(0)
        done = torch.cuda.Event()
        try:
            if device_name == "nvidia":
                # A kernel accidentally using the default stream would see the old inputs.
                with torch.cuda.stream(stream):
                    torch.cuda._sleep(25_000_000)
            handle = stream.cuda_stream
            api.memcpy_async(x.data_ptr(), a.data_ptr(), size, MemcpyKind.H2D, handle)
            api.memcpy_async(y.data_ptr(), b.data_ptr(), size, MemcpyKind.H2D, handle)
            Ops.add(out, x, y, stream=handle)
            Ops.add(y, out, y, stream=handle)
            api.memcpy_async(result.data_ptr(), y.data_ptr(), size, MemcpyKind.D2H, handle)
            done.record(stream)
            api.stream_synchronize(handle)
            assert done.query()
            torch.testing.assert_close(result, (a + b) + b, rtol=0, atol=0)
        finally:
            stream.synchronize()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--profile", action="store_true")
    args = parser.parse_args()
    testShapes = [(2, 3), (512, 4096)]
    if args.device == "metax":
        testDtypePrec = [
            ("f32", 1e-5, 1e-5),
            ("f16", 1e-3, 1e-3),
            ("bf16", 1e-3, 1e-3),
        ]
    else:
        testDtypePrec = [
            # type, atol, rtol
            ("f32", 1e-5, 1e-5),
            ("f16", 1e-3, 1e-3),
            ("bf16", 1e-3, 1e-3),
        ]
    print(f"Testing Ops.add on {args.device}")
    for shape in testShapes:
        for dtype_name, atol, rtol in testDtypePrec:
            test_op_add(shape, dtype_name, atol, rtol, args.device, args.profile)
    for dtype_name, _, _ in testDtypePrec:
        test_add_slices(args.device, dtype_name)
        test_add_overlapping_views(args.device, dtype_name)
        if args.device != "cpu":
            test_add_on_stream(args.device, dtype_name)

    print("\033[92mTest passed!\033[0m\n")
