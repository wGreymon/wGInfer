import torch
from test_utils import *
from wginfer.core import MemcpyKind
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    args = parser.parse_args()
    test_basic_runtime_api(args.device)
    test_stream_synchronize(args.device)
    
    print("\033[92mTest passed!\033[0m\n")
