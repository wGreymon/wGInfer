import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import torch
from test_utils import random_tensor, check_equal, benchmark, torch_dtype, wginfer_device, wginfer_dtype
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


def test_add_on_stream(device_name, dtype_name):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    with torch.cuda.device(0):
        stream = torch.cuda.Stream()
        a = torch.arange(32, dtype=torch_dtype(dtype_name), pin_memory=True)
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
            api.memcpy_async(result.data_ptr(), out.data_ptr(), size, MemcpyKind.D2H, handle)
            done.record(stream)
            api.stream_synchronize(handle)
            assert done.query()
            torch.testing.assert_close(result, a + b, rtol=0, atol=0)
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
    if args.device != "cpu":
        for dtype_name, _, _ in testDtypePrec:
            test_add_on_stream(args.device, dtype_name)

    print("\033[92mTest passed!\033[0m\n")
