import sys
import os

parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, parent_dir)
import torch
from test_utils import random_tensor, check_equal, benchmark, torch_dtype, wginfer_device, wginfer_dtype
from wginfer.core import MemcpyKind, Ops, RuntimeAPI, Tensor


def torch_linear(out, x, w, bias):
    torch.nn.functional.linear(x, w, bias, out=out)


def test_op_linear(
    out_shape,
    x_shape,
    w_shape,
    use_bias=True,
    dtype_name="f32",
    atol=1e-5,
    rtol=1e-5,
    device_name="cpu",
    profile=False,
):
    print(f"   out {out_shape}, x {x_shape}, w {w_shape}, bias {use_bias}, dtype <{dtype_name}>")
    x, x_ = random_tensor(x_shape, dtype_name, device_name, scale=0.1)
    w, w_ = random_tensor(w_shape, dtype_name, device_name, scale=0.01)

    bias, bias_ = None, None
    if use_bias:
        bias, bias_ = random_tensor((w_shape[0],), dtype_name, device_name)

    out, out_ = random_tensor(out_shape, dtype_name, device_name)
    torch_linear(out, x, w, bias)
    Ops.linear(out_, x_, w_, bias_)

    assert check_equal(out_, out, atol=atol, rtol=rtol)

    if profile:
        benchmark(
            lambda: torch_linear(out, x, w, bias),
            lambda: Ops.linear(out_, x_, w_, bias_),
            device_name,
        )


def test_linear_on_stream(device_name, dtype_name, device_id=0):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    with torch.cuda.device(device_id):
        dtype = torch_dtype(dtype_name)
        x = torch.arange(16, dtype=dtype, pin_memory=True).reshape(2, 8)
        weight = torch.eye(8, dtype=dtype).pin_memory()
        bias = torch.full((8,), 3, dtype=dtype, pin_memory=True)
        result = torch.zeros_like(x, pin_memory=True)
        tensors = [Tensor(t.shape, dtype=wginfer_dtype(dtype_name), device=device, device_id=device_id)
                   for t in (x, weight, bias, result)]
        inp, w, b, out = tensors
        zero = torch.zeros_like(weight, pin_memory=True)
        for tensor in tensors:
            tensor.load(zero.data_ptr())

        # Warm up GEMM and bias before checking ordering across independent streams.
        Ops.linear(out, inp, w, b)
        api.stream_synchronize(0)
        for stream, use_bias in ((torch.cuda.Stream(), True), (torch.cuda.Stream(), False),
                                 (torch.cuda.default_stream(), True)):
            inp.load(zero.data_ptr())
            out.load(zero.data_ptr())
            api.stream_synchronize(0)
            handle = stream.cuda_stream
            done = torch.cuda.Event()
            try:
                if device_name == "nvidia":
                    with torch.cuda.stream(stream):
                        torch.cuda._sleep(25_000_000)
                for host, dest in ((x, inp), (weight, w), (bias, b)):
                    api.memcpy_async(dest.data_ptr(), host.data_ptr(), host.numel() * host.element_size(),
                                     MemcpyKind.H2D, handle)
                if handle == 0:
                    Ops.linear(out, inp, w, b)
                elif use_bias:
                    Ops.linear(out, inp, w, b, stream=handle)
                else:
                    Ops.linear(out, inp, w, stream=handle)
                api.memcpy_async(result.data_ptr(), out.data_ptr(), result.numel() * result.element_size(),
                                 MemcpyKind.D2H, handle)
                done.record(stream)
                api.stream_synchronize(handle)
                assert done.query()
                torch.testing.assert_close(result, x + bias if use_bias else x, rtol=0, atol=0)
            finally:
                stream.synchronize()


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
        ((2, 3), (2, 4), (3, 4), True),
        ((2, 3), (2, 4), (3, 4), False),
        ((512, 4096), (512, 4096), (4096, 4096), True),
        # M=1 decode-like cases
        ((1, 4096), (1, 4096), (4096, 4096), True),
        ((1, 11008), (1, 4096), (11008, 4096), True),
        ((1, 4096), (1, 11008), (4096, 11008), True),
    ]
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

    print(f"Testing Ops.linear on {args.device}")
    for shapes in testShapes:
        for dtype_name, atol, rtol in testDtypePrec:
            test_op_linear(*shapes, dtype_name, atol, rtol, args.device, args.profile)
    if args.device != "cpu":
        device_count = RuntimeAPI(wginfer_device(args.device)).get_device_count()
        for device_id in ([0, 1, 0] if device_count > 1 else [0]):
            for dtype_name, _, _ in testDtypePrec:
                test_linear_on_stream(args.device, dtype_name, device_id)

    print("\033[92mTest passed!\033[0m\n")
