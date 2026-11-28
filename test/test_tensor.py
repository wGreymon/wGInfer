import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest import TestCase

import torch
from test_utils import *
from wginfer.core import Tensor


def test_tensor(device_name: str = "cpu"):
    torch_tensor_host = torch.arange(60, dtype=torch_dtype("i64")).reshape(3, 4, 5)
    torch_tensor = torch_tensor_host.to(torch_baseline_device(device_name))
    wginfer_tensor = Tensor(
        (3, 4, 5), dtype=wginfer_dtype("i64"), device=wginfer_device(device_name)
    )

    # Test load
    print("===Test load===")
    wginfer_tensor.load(torch_tensor_host.data_ptr())
    wginfer_tensor.debug()
    assert wginfer_tensor.is_contiguous() == torch_tensor.is_contiguous()
    assert check_equal(wginfer_tensor, torch_tensor)

    # Test view
    print("===Test view===")
    torch_tensor_view = torch_tensor.view(6, 10)
    wginfer_tensor_view = wginfer_tensor.view(6, 10)
    wginfer_tensor_view.debug()
    assert wginfer_tensor_view.shape() == torch_tensor_view.shape
    assert wginfer_tensor_view.strides() == torch_tensor_view.stride()
    assert wginfer_tensor_view.is_contiguous() == torch_tensor_view.is_contiguous()
    assert check_equal(wginfer_tensor_view, torch_tensor_view)

    # Test permute
    print("===Test permute===")
    torch_tensor_perm = torch_tensor.permute(2, 0, 1)
    wginfer_tensor_perm = wginfer_tensor.permute(2, 0, 1)
    wginfer_tensor_perm.debug()
    assert wginfer_tensor_perm.shape() == torch_tensor_perm.shape
    assert wginfer_tensor_perm.strides() == torch_tensor_perm.stride()
    assert wginfer_tensor_perm.is_contiguous() == torch_tensor_perm.is_contiguous()
    assert check_equal(wginfer_tensor_perm, torch_tensor_perm)

    # Test slice
    print("===Test slice===")
    torch_tensor_slice = torch_tensor[:, :, 1:4]
    wginfer_tensor_slice = wginfer_tensor.slice(2, 1, 4)
    wginfer_tensor_slice.debug()
    assert wginfer_tensor_slice.shape() == torch_tensor_slice.shape
    assert wginfer_tensor_slice.strides() == torch_tensor_slice.stride()
    assert wginfer_tensor_slice.is_contiguous() == torch_tensor_slice.is_contiguous()
    assert check_equal(wginfer_tensor_slice, torch_tensor_slice)


def test_contiguous_views(device_name: str = "cpu"):
    device = wginfer_device(device_name)
    expected = torch.arange(32, dtype=torch.int64)
    base = Tensor((32,), dtype=DataType.I64, device=device)
    base.load(expected.data_ptr())
    segment = base.slice(0, 4, 20)
    matrix = segment.view(2, 8)
    assert matrix.data_ptr() == segment.data_ptr() == base.data_ptr() + 4 * expected.element_size()
    assert matrix.strides() == (8, 1)

    values = torch.arange(100, 116, dtype=torch.int64)
    matrix.load(values.data_ptr())
    expected[4:20] = values
    assert check_equal(base, expected.to(torch_baseline_device(device_name)), strict=True)
    with TestCase().assertRaises(ValueError):
        segment.view(4, 8)

    # A one-row slice has a row stride inherited from the wider parent.
    row = matrix.slice(0, 1, 2).slice(1, 1, 5)
    assert row.is_contiguous() and row.numel() == 4
    square = row.view(2, 2)
    assert square.data_ptr() == row.data_ptr() and square.strides() == (2, 1)
    assert check_equal(square, expected[13:17].view(2, 2).to(torch_baseline_device(device_name)), strict=True)
    scalar = row.slice(1, 0, 1).view()
    assert scalar.numel() == 1 and scalar.strides() == ()
    assert scalar.view(1).data_ptr() == row.data_ptr()
    with TestCase().assertRaisesRegex(RuntimeError, "contiguous"):
        matrix.permute(1, 0).view(16)


def test_empty_and_oversized_views(device_name: str = "cpu"):
    device = wginfer_device(device_name)
    empty = Tensor((0, 3), device=device)
    part = empty.slice(1, 1, 3).permute(1, 0)
    assert part.numel() == 0 and part.is_contiguous()
    view = part.view(2, 0, 7)
    assert view.shape() == (2, 0, 7) and view.strides() == (0, 7, 1)
    assert view.data_ptr() == part.data_ptr() == empty.data_ptr()
    view.load(0)
    with TestCase().assertRaises(ValueError):
        view.view(1)

    # Even when the element count is zero, every stored stride must fit.
    assert empty.view(0, sys.maxsize).strides() == (sys.maxsize, 1)
    count_overflow = (4, sys.maxsize // 2 + 1)
    stride_overflow = (0, sys.maxsize + 1)
    for shape in (count_overflow, stride_overflow):
        with TestCase().assertRaises(OverflowError):
            empty.view(*shape)
        with TestCase().assertRaises(OverflowError):
            Tensor(shape, dtype=DataType.BYTE, device=device)
    with TestCase().assertRaises(OverflowError):
        Tensor((sys.maxsize // 2 + 1,), dtype=DataType.I64, device=device)


def test_storage_outlives_thread(device_name: str = "cpu"):
    device = wginfer_device(device_name)
    source = torch.arange(8, dtype=torch.int64)

    def create_views(storage_device):
        # Select the allocating backend, including its host-allocation path.
        probe = Tensor((1,), dtype=DataType.I64, device=device)
        probe.load(source.data_ptr())
        base = Tensor((8,), dtype=DataType.I64, device=storage_device)
        base.load(source.data_ptr())
        return base.slice(0, 2, 6), base.slice(0, 4, 8)

    storage_devices = [device] if device == DeviceType.CPU else [device, DeviceType.CPU]
    for storage_device in storage_devices:
        with ThreadPoolExecutor(max_workers=1) as worker:
            left, right = worker.submit(create_views, storage_device).result()
        # The worker's thread-local Runtime and the original Tensor are gone.
        assert left.device_type() == right.device_type() == storage_device
        assert left.device_id() == right.device_id() == 0
        reference_device = torch_baseline_device(
            "cpu" if storage_device == DeviceType.CPU else device_name
        )
        assert check_equal(left, source[2:6].to(reference_device), strict=True)
        replacement = torch.tensor([20, 30, 40, 50], dtype=torch.int64)
        left.load(replacement.data_ptr())
        del left
        expected = torch.tensor([40, 50, 6, 7], device=reference_device)
        assert check_equal(right, expected, strict=True)
        del right


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    args = parser.parse_args()

    test_tensor(args.device)
    test_contiguous_views(args.device)
    test_empty_and_oversized_views(args.device)
    test_storage_outlives_thread(args.device)

    print("\n\033[92mTest passed!\033[0m\n")
