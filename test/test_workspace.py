import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from unittest import TestCase

import torch

from test_utils import wginfer_device
from wginfer.core import DataType, MemcpyKind, Ops, RuntimeAPI, StorageWorkspace, Tensor


def test_storage_workspace(device_name="cpu"):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    if api.get_device_count() == 0:
        return
    gpu = device_name != "cpu"
    with torch.cuda.device(0) if gpu else nullcontext():
        original = torch.arange(16, dtype=torch.float32, pin_memory=gpu).reshape(2, 8)
        replacement = torch.full_like(original, -3, pin_memory=gpu)
        results = [torch.empty_like(original, pin_memory=gpu) for _ in range(2)]
        nbytes = original.numel() * original.element_size()
        workspace = StorageWorkspace(nbytes, device)
        assertions = TestCase()
        with assertions.assertRaises(ValueError):
            workspace.acquire(original.numel() + 1, DataType.F32)

        weight = Tensor((8, 8), device=device)
        identity = torch.eye(8)
        weight.load(identity.data_ptr())
        first, second = [Tensor(original.shape, device=device) for _ in results]
        first.load(original.data_ptr())
        Ops.linear(second, first, weight)
        api.stream_synchronize(0)

        pairs = [(None, None)]
        caller_device = 0
        if gpu:
            a, b, default = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.default_stream()
            pairs = [(a, a), (a, b), (default, b), (a, default)]
            caller_device = 1 if api.get_device_count() > 1 else 0
        for producer, consumer in pairs:
            read = producer.cuda_stream if gpu else 0
            reuse = consumer.cuda_stream if gpu else 0
            first.load(replacement.data_ptr())
            api.stream_synchronize(0)
            try:
                flat = workspace.acquire(original.numel(), DataType.F32, read)
                address = flat.data_ptr()
                inp = flat.view(*original.shape)
                del flat
                with assertions.assertRaisesRegex(RuntimeError, "live borrowers"):
                    workspace.acquire(1, stream=reuse)

                api.memcpy_async(address, original.data_ptr(), nbytes, MemcpyKind.H2D, read)
                if device_name == "nvidia":
                    with torch.cuda.stream(producer):
                        torch.cuda._sleep(50_000_000)
                Ops.linear(first, inp, weight, stream=read)
                with torch.cuda.device(caller_device) if gpu else nullcontext():
                    del inp
                    inp = workspace.acquire(original.numel(), DataType.F32, reuse).view(*original.shape)
                    if gpu:
                        assert torch.cuda.current_device() == caller_device
                assert inp.data_ptr() == address
                api.memcpy_async(address, replacement.data_ptr(), nbytes, MemcpyKind.H2D, reuse)
                Ops.linear(second, inp, weight, stream=reuse)
                del inp

                for host, output in zip(results, (first, second)):
                    api.memcpy_async(host.data_ptr(), output.data_ptr(), nbytes, MemcpyKind.D2H, reuse)
                api.stream_synchronize(reuse)
                torch.testing.assert_close(results[0], original, rtol=0, atol=0)
                torch.testing.assert_close(results[1], replacement, rtol=0, atol=0)
            finally:
                api.stream_synchronize(read)
                api.stream_synchronize(reuse)

        # A shorter final borrow stays usable after its workspace is destroyed.
        prefix = workspace.acquire(8, DataType.F32)
        del workspace
        assert prefix.shape() == (8,) and prefix.data_ptr() == address
        api.memcpy_async(results[0].data_ptr(), prefix.data_ptr(), nbytes // 2, MemcpyKind.D2H, 0)
        api.stream_synchronize(0)
        torch.testing.assert_close(results[0][0], replacement[0], rtol=0, atol=0)


def test_workspace_growth(device_name="cpu"):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    gpu = device_name != "cpu"
    if api.get_device_count() == 0:
        return
    # Growth must still use the original allocation resource after its thread exits.
    with ThreadPoolExecutor(max_workers=1) as worker:
        workspace = worker.submit(StorageWorkspace, device=device).result()
    assertions = TestCase()
    with torch.cuda.device(0) if gpu else nullcontext():
        producer, consumer = (torch.cuda.Stream(), torch.cuda.Stream()) if gpu else (None, None)
        read = producer.cuda_stream if gpu else 0
        reuse = consumer.cuda_stream if gpu else 0
        source = torch.arange(8, dtype=torch.float32, pin_memory=gpu)
        result = torch.full_like(source, -1, pin_memory=gpu)
        empty = workspace.acquire_tensor((0, 4), DataType.F32)
        assert workspace.capacity == 0 and empty.numel() == 0
        del empty

        short = workspace.acquire_tensor((2, 4), DataType.F32, read)
        assert workspace.capacity == 32 and short.strides() == (4, 1)
        alias = short.view(8)
        del short
        with assertions.assertRaisesRegex(RuntimeError, "live borrowers"):
            workspace.acquire_tensor((4, 8), DataType.F32, reuse)
        assert workspace.capacity == 32
        try:
            api.memcpy_async(alias.data_ptr(), source.data_ptr(), 32, MemcpyKind.H2D, read)
            if device_name == "nvidia":
                with torch.cuda.stream(producer):
                    torch.cuda._sleep(25_000_000)
            api.memcpy_async(result.data_ptr(), alias.data_ptr(), 32, MemcpyKind.D2H, read)
            copied = api.record_event(read)
            del alias
            large = workspace.acquire_tensor((4, 8), DataType.F32, reuse)
            assert copied.query()
            torch.testing.assert_close(result, source, rtol=0, atol=0)
            assert workspace.capacity == 128 and large.shape() == (4, 8)
            address = large.data_ptr()
            del large
        finally:
            api.stream_synchronize(read)
            api.stream_synchronize(reuse)

        with assertions.assertRaises(OverflowError):
            workspace.acquire_tensor((sys.maxsize,), DataType.F64)
        with assertions.assertRaises(ValueError):
            workspace.acquire_tensor((2,), DataType.INVALID)
        with assertions.assertRaises(MemoryError):
            workspace.acquire_tensor((sys.maxsize,), DataType.BYTE)
        assert workspace.capacity == 128
        scalar = workspace.acquire_tensor((), DataType.F64)
        assert scalar.shape() == () and scalar.numel() == 1 and scalar.data_ptr() == address
        del scalar
        # Retry a real op on the original buffer after the failed allocation.
        again = workspace.acquire_tensor((2, 4), DataType.F32)
        assert again.data_ptr() == address and again.dtype() == DataType.F32
        again.load(source.data_ptr())
        Ops.add(again, again, again)
        api.memcpy_sync(result.data_ptr(), address, 32, MemcpyKind.D2H)
        torch.testing.assert_close(result, source + source, rtol=0, atol=0)
        del again
        assert workspace.acquire_tensor((4, 8), DataType.F32).data_ptr() == address


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "nvidia", "metax"), default="cpu")
    args = parser.parse_args()
    test_storage_workspace(args.device)
    test_workspace_growth(args.device)
    print(f"Storage workspace passed on {args.device}")
