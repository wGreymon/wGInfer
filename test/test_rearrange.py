import argparse
import itertools
from unittest import TestCase

import torch

from test_utils import wginfer_device
from wginfer.core import DataType, DeviceType, MemcpyKind, Ops, RuntimeAPI, StorageWorkspace, Tensor


def read_contiguous(tensor, dtype):
    result = torch.empty(tensor.shape(), dtype=dtype)
    api = RuntimeAPI(tensor.device_type())
    kind = MemcpyKind.H2H if tensor.device_type() == DeviceType.CPU else MemcpyKind.D2H
    api.memcpy_sync(result.data_ptr(), tensor.data_ptr(), result.nbytes, kind)
    return result


def check_layouts(device):
    # Integer storage patterns also exercise float bit patterns without rounding or NaN comparisons.
    for dtype, bits in ((DataType.U8, torch.uint8), (DataType.BF16, torch.int16),
                        (DataType.F32, torch.int32), (DataType.F64, torch.int64)):
        host = torch.arange(60).reshape(3, 4, 5).to(bits) * 153
        inp = Tensor(host.shape, dtype=dtype, device=device)
        inp.load(host.data_ptr())
        for order in itertools.permutations(range(3)):
            for start in (0, 1, 3):
                src = inp.slice(1, start, 4).permute(*order)
                expected = host[:, start:, :].permute(*order).contiguous()
                out = src.contiguous()
                assert out.is_contiguous() and out.shape() == src.shape()
                assert (out.data_ptr() == src.data_ptr()) == src.is_contiguous()
                assert torch.equal(read_contiguous(out, bits), expected)

        scalar = inp.view(60).slice(0, 7, 8).view()
        assert scalar.contiguous().data_ptr() == scalar.data_ptr()
        empty = Tensor((3, 0), dtype=dtype, device=device).permute(1, 0)
        assert empty.contiguous().shape() == (0, 3)
        Ops.rearrange(empty, empty)


def check_aliases(device):
    host = torch.arange(20, dtype=torch.int32)
    base = Tensor((20,), dtype=DataType.I32, device=device)
    base.load(host.data_ptr())
    # Copy two elements into the gap between them in the same backing storage.
    col = base.view(2, 10).slice(1, 1, 2)
    dst = base.slice(0, 5, 7).view(2, 1)
    Ops.rearrange(dst, col)
    host[5:7] = host[[1, 11]]
    Ops.rearrange(dst, dst)
    with TestCase().assertRaisesRegex(ValueError, "overlap"):
        Ops.rearrange(base.slice(0, 10, 12).view(2, 1), col)
    with TestCase().assertRaisesRegex(ValueError, "overlap"):
        Ops.rearrange(base.view(4, 5), base.view(5, 4).permute(1, 0))
    with TestCase().assertRaisesRegex(ValueError, "contiguous"):
        Ops.rearrange(col, dst)
    assert torch.equal(read_contiguous(base, torch.int32), host)
    independent = col.contiguous()
    zeros = torch.zeros(2, dtype=torch.int32)
    independent.load(zeros.data_ptr())
    assert torch.equal(read_contiguous(base, torch.int32), host)


def check_linear(device):
    host = torch.arange(21, dtype=torch.float32).view(3, 7)
    weights = torch.arange(15, dtype=torch.float32).view(5, 3)
    inp = Tensor(host.shape, device=device)
    inp.load(host.data_ptr())
    weight = Tensor(weights.shape, device=device)
    weight.load(weights.data_ptr())
    out = Tensor((6, 5), device=device)
    workspace = StorageWorkspace(device=device)
    parent = workspace.acquire_tensor((20,), DataType.F32)
    guards = torch.full((20,), -99.0)
    parent.load(guards.data_ptr())
    scratch = parent.slice(0, 1, 19).view(6, 3)
    Ops.rearrange(scratch, inp.slice(1, 1, 7).permute(1, 0))
    Ops.linear(out, scratch, weight)
    expected = host[:, 1:].T.contiguous()
    guards[1:-1] = expected.flatten()
    assert torch.equal(read_contiguous(parent, torch.float32), guards)
    assert torch.equal(read_contiguous(out, torch.float32), expected @ weights.T)


def check_cuda_streams():
    device = DeviceType.NVIDIA
    api = RuntimeAPI(device)
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    host = torch.arange(33 * 65, dtype=torch.int32, pin_memory=True).view(33, 65)
    other = torch.full_like(host, -17, pin_memory=True)
    results = [torch.empty_like(host, pin_memory=True) for _ in range(2)]
    inp = Tensor(host.shape, dtype=DataType.I32, device=device)
    inp.load(other.data_ptr())
    workspace = StorageWorkspace(host.nbytes, device)
    a, b = producer.cuda_stream, consumer.cuda_stream
    # Warm the kernel before delaying production, so an accidental default-stream launch races.
    inp.permute(1, 0).contiguous()
    api.stream_synchronize(0)
    try:
        stage = workspace.acquire_tensor((65, 33), DataType.I32, a)
        address = stage.data_ptr()
        with torch.cuda.stream(producer):
            torch.cuda._sleep(25_000_000)
        api.memcpy_async(inp.data_ptr(), host.data_ptr(), host.nbytes, MemcpyKind.H2D, a)
        Ops.rearrange(stage, inp.permute(1, 0), stream=a)
        api.memcpy_async(results[0].data_ptr(), address, host.nbytes, MemcpyKind.D2H, a)
        del stage
        stage = workspace.acquire_tensor((65, 33), DataType.I32, b)
        assert stage.data_ptr() == address
        with torch.cuda.stream(consumer):
            torch.cuda._sleep(25_000_000)
        api.memcpy_async(address, other.data_ptr(), host.nbytes, MemcpyKind.H2D, b)
        result = stage.permute(1, 0).contiguous(stream=b)
        api.memcpy_async(results[1].data_ptr(), result.data_ptr(), host.nbytes, MemcpyKind.D2H, b)
        del stage
        api.stream_synchronize(b)
        assert torch.equal(results[0].view(65, 33), host.T)
        assert torch.equal(results[1], other)
    finally:
        api.stream_synchronize(a)
        api.stream_synchronize(b)


def test_rearrange(device_name="cpu"):
    device = wginfer_device(device_name)
    check_layouts(device)
    check_aliases(device)
    check_linear(device)
    if device_name == "nvidia":
        check_cuda_streams()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "nvidia"), default="cpu")
    args = parser.parse_args()
    test_rearrange(args.device)
    print(f"Tensor rearrangement passed on {args.device}")
