from enum import IntEnum
from typing import Sequence

from .core import DataType, DeviceType, Tensor


class Qwen2Meta:
    dtype: DataType
    nlayer: int
    hs: int
    nh: int
    nkvh: int
    dh: int
    di: int
    maxseq: int
    voc: int
    epsilon: float
    theta: float
    end_token: int
    def __init__(self) -> None: ...


class Qwen2Request:
    def infer(
        self,
        token_ids: Sequence[int],
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> int: ...
    @property
    def page_ids(self) -> list[int]: ...
    def reset_cache(self) -> None: ...
    def kv_cache_stats(self) -> dict[str, int]: ...


class Qwen2Model:
    def __init__(
        self,
        meta: Qwen2Meta,
        device: DeviceType,
        device_id: int = 0,
        kv_page_size: int | None = None,
        kv_pool_pages: int = 0,
    ) -> None: ...
    def meta(self) -> Qwen2Meta: ...
    def create_request(self) -> Qwen2Request: ...
    def reset_cache(self) -> None: ...
    def kv_pool_stats(self) -> dict[str, int]: ...
    def kv_cache_stats(self) -> dict[str, int]: ...
    def set_weight(self, name: str, tensor: Tensor) -> None: ...
    def set_layer_weight(self, name: str, layer_idx: int, tensor: Tensor) -> None: ...
    def infer(
        self,
        token_ids: Sequence[int],
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> int: ...


class Qwen3_5LayerType(IntEnum):
    LINEAR_ATTENTION = ...
    FULL_ATTENTION = ...


class Qwen3_5Meta:
    dtype: DataType
    nlayer: int
    hs: int
    nh: int
    nkvh: int
    dh: int
    di: int
    maxseq: int
    voc: int
    epsilon: float
    theta: float
    end_token: int
    tie_word_embeddings: bool
    full_attention_interval: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    partial_rotary_factor: float
    mrope_interleaved: bool
    mrope_section_t: int
    mrope_section_h: int
    mrope_section_w: int
    def __init__(self) -> None: ...


class Qwen3_5Model:
    def __init__(
        self,
        meta: Qwen3_5Meta,
        layer_types: Sequence[Qwen3_5LayerType],
        device: DeviceType,
        device_id: int = 0,
    ) -> None: ...
    def meta(self) -> Qwen3_5Meta: ...
    def layer_types(self) -> list[Qwen3_5LayerType]: ...
    def reset_cache(self) -> None: ...
    def cache_len(self) -> int: ...
    def rope_delta(self) -> int: ...
    def set_weight(self, name: str, tensor: Tensor) -> None: ...
    def set_layer_weight(self, name: str, layer_idx: int, tensor: Tensor) -> None: ...
    def forward_logits(self, token_ids: Sequence[int]) -> Tensor: ...
    def forward_logits_embeds(
        self,
        inputs_embeds: Tensor,
        position_ids: Sequence[int] | None = None,
        rope_delta: int = 0,
    ) -> Tensor: ...
    def infer(
        self,
        token_ids: Sequence[int],
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> int: ...
    def infer_embeds(
        self,
        inputs_embeds: Tensor,
        position_ids: Sequence[int] | None = None,
        rope_delta: int = 0,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> int: ...
    def build_multimodal_embeds(
        self,
        token_ids: Sequence[int],
        image_embeds: Tensor | None = None,
        image_token_id: int = -1,
        video_embeds: Tensor | None = None,
        video_token_id: int = -1,
    ) -> Tensor: ...


class Qwen3_5VisionMeta:
    dtype: DataType
    depth: int
    hidden_size: int
    intermediate_size: int
    num_heads: int
    in_channels: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    out_hidden_size: int
    num_position_embeddings: int
    layer_norm_eps: float
    rope_theta: float
    def __init__(self) -> None: ...


class Qwen3_5VisionModel:
    def __init__(
        self,
        meta: Qwen3_5VisionMeta,
        device: DeviceType,
        device_id: int = 0,
    ) -> None: ...
    def meta(self) -> Qwen3_5VisionMeta: ...
    def set_weight(self, name: str, tensor: Tensor) -> None: ...
    def set_block_weight(self, name: str, block_idx: int, tensor: Tensor) -> None: ...
    def forward(self, pixel_values: Tensor, grid_thw: Sequence[int]) -> Tensor: ...
