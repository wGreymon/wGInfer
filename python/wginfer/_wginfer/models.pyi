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
