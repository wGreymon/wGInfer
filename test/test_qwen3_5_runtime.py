import argparse

import torch

from wginfer.core import DataType
from wginfer.core import DeviceType
from wginfer.core import RuntimeAPI
from wginfer.core import Tensor
from wginfer.models import Qwen3_5LayerType
from wginfer.models import Qwen3_5Meta
from wginfer.models import Qwen3_5Model


def _device(device_name: str) -> DeviceType:
    return {
        "cpu": DeviceType.CPU,
        "nvidia": DeviceType.NVIDIA,
    }[device_name]


def _tiny_full_attention_meta() -> Qwen3_5Meta:
    meta = Qwen3_5Meta()
    meta.dtype = DataType.BF16
    meta.nlayer = 1
    meta.hs = 8
    meta.nh = 2
    meta.nkvh = 1
    meta.dh = 4
    meta.di = 16
    meta.maxseq = 72
    meta.voc = 32
    meta.epsilon = 1e-6
    meta.theta = 10_000.0
    meta.end_token = 31
    meta.tie_word_embeddings = False
    meta.full_attention_interval = 1
    meta.linear_num_key_heads = 1
    meta.linear_num_value_heads = 1
    meta.linear_key_head_dim = 4
    meta.linear_value_head_dim = 4
    meta.linear_conv_kernel_dim = 4
    meta.partial_rotary_factor = 0.5
    return meta


def _tiny_full_attention_weights() -> dict[str, torch.Tensor]:
    torch.manual_seed(7)
    shapes = {
        "in_embed": (32, 8),
        "out_embed": (32, 8),
        "out_norm_w": (8,),
        "attn_norm_w": (8,),
        "mlp_norm_w": (8,),
        "mlp_gate_w": (16, 8),
        "mlp_up_w": (16, 8),
        "mlp_down_w": (8, 16),
        "full_attn_q_w": (16, 8),
        "full_attn_k_w": (4, 8),
        "full_attn_v_w": (4, 8),
        "full_attn_o_w": (8, 8),
        "full_attn_q_norm_w": (4,),
        "full_attn_k_norm_w": (4,),
    }
    weights = {}
    for name, shape in shapes.items():
        if name.endswith("norm_w"):
            weights[name] = torch.ones(shape, dtype=torch.bfloat16)
        else:
            weights[name] = (torch.randn(shape) * 0.08).to(torch.bfloat16).contiguous()
    return weights


def _runtime_tensor(host: torch.Tensor, device: DeviceType) -> Tensor:
    tensor = Tensor(shape=list(host.shape), dtype=DataType.BF16, device=device)
    tensor.load(host.data_ptr())
    return tensor


def _build_tiny_full_attention_model(
    device: DeviceType,
    weights: dict[str, torch.Tensor],
) -> Qwen3_5Model:
    model = Qwen3_5Model(
        _tiny_full_attention_meta(),
        [Qwen3_5LayerType.FULL_ATTENTION],
        device,
        0,
    )
    for name, host_weight in weights.items():
        tensor = _runtime_tensor(host_weight, device)
        if name in {"in_embed", "out_embed", "out_norm_w"}:
            model.set_weight(name, tensor)
        else:
            model.set_layer_weight(name, 0, tensor)
    return model


def test_full_attention_cache_growth(device_name: str = "cpu") -> None:
    device = _device(device_name)
    if RuntimeAPI(device).get_device_count() == 0:
        return

    weights = _tiny_full_attention_weights()
    full_model = _build_tiny_full_attention_model(device, weights)
    incremental_model = _build_tiny_full_attention_model(device, weights)
    tokens = [(index * 7 + 3) % 31 for index in range(66)]

    expected = int(full_model.infer(tokens, 1, 1.0, 1.0))
    actual = -1
    for token in tokens:
        actual = int(incremental_model.infer([token], 1, 1.0, 1.0))

    assert actual == expected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia"])
    args = parser.parse_args()
    test_full_attention_cache_growth(args.device)
    print("\033[92mTest passed!\033[0m\n")
