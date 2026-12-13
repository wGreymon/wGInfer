from unittest import TestCase

import torch
from test_utils import *
from wginfer.core import MemcpyKind
from wginfer.core import Ops
from wginfer.core import RuntimeAPI
import argparse


def test_basic_runtime_api(device_name: str = "cpu"):

    api = RuntimeAPI(wginfer_device(device_name))

    ndev = api.get_device_count()
    print(f"Found {ndev} {device_name} devices")
    if ndev == 0:
        print("     Skipped")
        return

    for i in range(ndev):
        print(f"Testing device {i}...")
        api.set_device(i)
        test_memcpy(api, 1024 * 1024)

        print("     Passed")


def test_memcpy(api, size_bytes: int):
    a = torch.zeros((size_bytes,), dtype=torch.uint8, device=torch_device("cpu"))
    b = torch.ones_like(a)
    device_a = api.malloc_device(size_bytes)
    device_b = api.malloc_device(size_bytes)
    try:
        # a -> device_a
        api.memcpy_sync(
            device_a,
            a.data_ptr(),
            size_bytes,
            MemcpyKind.H2D,
        )
        # device_a -> device_b
        api.memcpy_sync(
            device_b,
            device_a,
            size_bytes,
            MemcpyKind.D2D,
        )
        # device_b -> b
        api.memcpy_sync(
            b.data_ptr(),
            device_b,
            size_bytes,
            MemcpyKind.D2H,
        )

        torch.testing.assert_close(a, b)
    finally:
        api.free_device(device_b)
        api.free_device(device_a)


def test_gpu_copy_errors(device_name):
    if device_name == "cpu":
        return
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    if api.get_device_count() == 0:
        return
    device_tensor = Tensor((1,), dtype=DataType.F32, device=device)
    host = torch.tensor([3.0])
    for asynchronous in (False, True):
        with TestCase().assertRaises(RuntimeError):
            if asynchronous:
                api.memcpy_async(0, host.data_ptr(), 4, MemcpyKind.H2D, 0)
            else:
                api.memcpy_sync(0, host.data_ptr(), 4, MemcpyKind.H2D)
        device_tensor.load(host.data_ptr())
        Ops.add(device_tensor, device_tensor, device_tensor)
        result = torch.empty_like(host)
        api.memcpy_sync(result.data_ptr(), device_tensor.data_ptr(), 4, MemcpyKind.D2H)
        assert result.item() == 6.0


def test_stream_synchronize(device_name: str = "cpu"):
    api = RuntimeAPI(wginfer_device(device_name))
    if api.get_device_count() == 0:
        return
    if device_name == "cpu":
        # CPU copies complete inline and use the null stream.
        source = torch.tensor([17])
        result = torch.zeros_like(source)
        api.memcpy_async(result.data_ptr(), source.data_ptr(), source.element_size(), MemcpyKind.H2H, 0)
        api.stream_synchronize(0)
        assert result.item() == 17
        return

    with torch.cuda.device(0):
        source = torch.tensor([17], device=torch_device(device_name))
        result = torch.empty_like(source, device="cpu", pin_memory=True)
        torch.cuda.synchronize()
        for stream in (torch.cuda.default_stream(), torch.cuda.Stream()):
            result.zero_()
            done = torch.cuda.Event()
            try:
                with torch.cuda.stream(stream):
                    if device_name == "nvidia":
                        # Keep work pending long enough to detect an early return.
                        torch.cuda._sleep(25_000_000)
                    api.memcpy_async(result.data_ptr(), source.data_ptr(), source.element_size(),
                                     MemcpyKind.D2H, stream.cuda_stream)
                    done.record(stream)
                api.stream_synchronize(stream.cuda_stream)
                assert done.query(), "stream_synchronize returned with pending work"
                assert result.item() == 17
            finally:
                stream.synchronize()


def test_event_orders_buffer_reuse(device_name: str = "cpu"):
    device = wginfer_device(device_name)
    api = RuntimeAPI(device)
    if api.get_device_count() == 0:
        return
    if device_name == "cpu":
        event = api.record_event()
        assert event.query()
        event.wait()
        event.synchronize()
        return

    with torch.cuda.device(0):
        original = torch.arange(16, dtype=torch.float32, pin_memory=True).reshape(2, 8)
        replacement = torch.full_like(original, -3, pin_memory=True)
        weight = Tensor((8, 8), device=device)
        identity = torch.eye(8, dtype=original.dtype)
        weight.load(identity.data_ptr())
        scratch, first, second = [Tensor(original.shape, device=device) for _ in range(3)]
        first_host, second_host = [torch.empty_like(original, pin_memory=True) for _ in range(2)]
        nbytes = original.numel() * original.element_size()

        scratch.load(original.data_ptr())
        Ops.linear(first, scratch, weight)
        api.stream_synchronize(0)
        a, b, default = torch.cuda.Stream(), torch.cuda.Stream(), torch.cuda.default_stream()
        caller_device = 1 if api.get_device_count() > 1 else 0
        for producer, consumer in ((a, b), (default, b), (a, default)):
            read_stream, reuse_stream = producer.cuda_stream, consumer.cuda_stream
            first.load(replacement.data_ptr())
            api.stream_synchronize(0)
            try:
                api.memcpy_async(scratch.data_ptr(), original.data_ptr(), nbytes, MemcpyKind.H2D, read_stream)
                if device_name == "nvidia":
                    with torch.cuda.stream(producer):
                        torch.cuda._sleep(50_000_000)
                Ops.linear(first, scratch, weight, stream=read_stream)
                # If this earlier marker is pending, the later event must also be pending.
                earlier = torch.cuda.Event()
                earlier.record(producer)
                last_read = api.record_event(read_stream)
                with torch.cuda.device(caller_device):
                    assert not last_read.query() or earlier.query()
                    last_read.wait(reuse_stream)
                    del last_read  # A queued wait survives destruction of its event.
                    assert torch.cuda.current_device() == caller_device

                api.memcpy_async(scratch.data_ptr(), replacement.data_ptr(), nbytes, MemcpyKind.H2D, reuse_stream)
                Ops.linear(second, scratch, weight, stream=reuse_stream)
                for dst, src in ((first_host, first), (second_host, second)):
                    api.memcpy_async(dst.data_ptr(), src.data_ptr(), nbytes, MemcpyKind.D2H, reuse_stream)
                copied = api.record_event(reuse_stream)
                with torch.cuda.device(caller_device):
                    copied.synchronize()
                    assert torch.cuda.current_device() == caller_device
                assert copied.query()
                torch.testing.assert_close(first_host, original, rtol=0, atol=0)
                torch.testing.assert_close(second_host, replacement, rtol=0, atol=0)
            finally:
                producer.synchronize()
                consumer.synchronize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    args = parser.parse_args()
    test_basic_runtime_api(args.device)
    test_gpu_copy_errors(args.device)
    test_stream_synchronize(args.device)
    test_event_orders_buffer_reuse(args.device)
    
    print("\033[92mTest passed!\033[0m\n")
