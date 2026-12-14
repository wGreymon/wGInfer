from __future__ import annotations

import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file as safetensors_load_file

from .._wginfer.core import DataType
from .._wginfer.core import DeviceType
from .._wginfer.core import Tensor
from .._wginfer.models import Qwen3_5LayerType
from .._wginfer.models import Qwen3_5Meta
from .._wginfer.models import Qwen3_5Model
from .._wginfer.models import Qwen3_5VisionMeta
from .._wginfer.models import Qwen3_5VisionModel
from ._config import ModelConfigView
from ._config import UnsupportedModelConfigError
from ._config import load_model_config
from ._config import resolve_model_config
from ._config import rope_theta_from_text_config


def is_qwen3_5_config(view: ModelConfigView) -> bool:
    candidates = {view.model_type, view.text_model_type}
    if any(candidate in {"qwen3_5", "qwen3_5_text"} for candidate in candidates if candidate):
        return True
    return any(arch.startswith("Qwen3_5") for arch in view.architectures)


def _qwen3_5_layer_types(text_config: dict[str, Any], nlayer: int) -> tuple[str, ...]:
    layer_types_cfg = text_config.get("layer_types")
    if isinstance(layer_types_cfg, list):
        layer_types = tuple(str(x) for x in layer_types_cfg)
    else:
        interval = int(text_config.get("full_attention_interval", 4))
        if interval <= 0:
            raise UnsupportedModelConfigError(
                "Qwen3.5 full_attention_interval must be positive when layer_types is omitted."
            )
        layer_types = tuple(
            "linear_attention" if (i + 1) % interval else "full_attention"
            for i in range(nlayer)
        )

    if len(layer_types) != nlayer:
        raise UnsupportedModelConfigError(
            f"Qwen3.5 layer_types length {len(layer_types)} does not match num_hidden_layers {nlayer}."
        )

    unsupported = sorted({x for x in layer_types if x not in {"linear_attention", "full_attention"}})
    if unsupported:
        raise UnsupportedModelConfigError(
            f"Unsupported Qwen3.5 layer_types: {', '.join(unsupported)}."
        )
    return layer_types


def _qwen3_5_end_token(text_config: dict[str, Any]) -> int:
    eos = text_config.get("eos_token_id", -1)
    if isinstance(eos, list):
        return int(eos[0]) if eos else -1
    if eos is None:
        return -1
    return int(eos)


def _qwen3_5_partial_rotary_factor(text_config: dict[str, Any]) -> float:
    rope_parameters = text_config.get("rope_parameters")
    if isinstance(rope_parameters, dict) and "partial_rotary_factor" in rope_parameters:
        return float(rope_parameters["partial_rotary_factor"])
    if "partial_rotary_factor" in text_config:
        return float(text_config["partial_rotary_factor"])
    return 0.25


def _qwen3_5_mrope_params(text_config: dict[str, Any]) -> tuple[bool, tuple[int, int, int]]:
    rope_parameters = text_config.get("rope_parameters")
    interleaved = True
    section = (11, 11, 10)
    if isinstance(rope_parameters, dict):
        if "mrope_interleaved" in rope_parameters:
            interleaved = bool(rope_parameters["mrope_interleaved"])
        raw_section = rope_parameters.get("mrope_section")
        if isinstance(raw_section, (list, tuple)) and len(raw_section) == 3:
            section = (int(raw_section[0]), int(raw_section[1]), int(raw_section[2]))
    return interleaved, section


@dataclass(frozen=True)
class Qwen3_5LayerSpec:
    index: int
    layer_type: str


@dataclass(frozen=True)
class Qwen3_5TextMeta:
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
    mrope_section: tuple[int, int, int]
    layer_types: tuple[str, ...]


@dataclass(frozen=True)
class Qwen3_5VisionConfigMeta:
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
    image_token_id: int
    video_token_id: int


@dataclass(frozen=True)
class Qwen3_5WeightIndex:
    total_size: int
    shard_files: tuple[str, ...]
    weight_map: dict[str, str]
    language_model_weight_count: int
    language_model_global_weight_count: int
    vision_weight_count: int
    mtp_weight_count: int


def parse_qwen3_5_text_meta(text_config: dict[str, Any]) -> Qwen3_5TextMeta:
    hs = int(text_config.get("hidden_size", 0))
    nh = int(text_config.get("num_attention_heads", 0))
    dh = int(text_config.get("head_dim", hs // nh if nh else 0))
    nlayer = int(text_config.get("num_hidden_layers", 0))
    layer_types = _qwen3_5_layer_types(text_config, nlayer)
    mrope_interleaved, mrope_section = _qwen3_5_mrope_params(text_config)

    return Qwen3_5TextMeta(
        dtype=DataType.BF16,
        nlayer=nlayer,
        hs=hs,
        nh=nh,
        nkvh=int(text_config.get("num_key_value_heads", nh)),
        dh=dh,
        di=int(text_config.get("intermediate_size", 0)),
        maxseq=int(text_config.get("max_position_embeddings", 0)),
        voc=int(text_config.get("vocab_size", 0)),
        epsilon=float(text_config.get("rms_norm_eps", 1e-6)),
        theta=rope_theta_from_text_config(text_config, 10_000_000.0),
        end_token=_qwen3_5_end_token(text_config),
        tie_word_embeddings=bool(text_config.get("tie_word_embeddings", False)),
        full_attention_interval=int(text_config.get("full_attention_interval", 4)),
        linear_num_key_heads=int(text_config.get("linear_num_key_heads", 0)),
        linear_num_value_heads=int(text_config.get("linear_num_value_heads", 0)),
        linear_key_head_dim=int(text_config.get("linear_key_head_dim", 0)),
        linear_value_head_dim=int(text_config.get("linear_value_head_dim", 0)),
        linear_conv_kernel_dim=int(text_config.get("linear_conv_kernel_dim", 0)),
        partial_rotary_factor=_qwen3_5_partial_rotary_factor(text_config),
        mrope_interleaved=mrope_interleaved,
        mrope_section=mrope_section,
        layer_types=layer_types,
    )


def parse_qwen3_5_vision_meta(raw_config: dict[str, Any]) -> Qwen3_5VisionConfigMeta | None:
    vision_config = raw_config.get("vision_config")
    if not isinstance(vision_config, dict):
        return None
    required_fields = (
        "depth",
        "hidden_size",
        "intermediate_size",
        "num_heads",
        "out_hidden_size",
        "num_position_embeddings",
    )
    if any(field not in vision_config for field in required_fields):
        return None

    rope_params = vision_config.get("rope_parameters")
    rope_theta = 10000.0
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        rope_theta = float(rope_params["rope_theta"])
    elif "rope_theta" in vision_config:
        rope_theta = float(vision_config["rope_theta"])

    return Qwen3_5VisionConfigMeta(
        dtype=DataType.BF16,
        depth=int(vision_config["depth"]),
        hidden_size=int(vision_config["hidden_size"]),
        intermediate_size=int(vision_config["intermediate_size"]),
        num_heads=int(vision_config["num_heads"]),
        in_channels=int(vision_config.get("in_channels", 3)),
        patch_size=int(vision_config.get("patch_size", 16)),
        temporal_patch_size=int(vision_config.get("temporal_patch_size", 2)),
        spatial_merge_size=int(vision_config.get("spatial_merge_size", 2)),
        out_hidden_size=int(vision_config["out_hidden_size"]),
        num_position_embeddings=int(vision_config["num_position_embeddings"]),
        layer_norm_eps=float(vision_config.get("layer_norm_eps", 1e-6)),
        rope_theta=rope_theta,
        image_token_id=int(raw_config.get("image_token_id", 248056)),
        video_token_id=int(raw_config.get("video_token_id", 248057)),
    )


def _normalize_token_ids(input_ids: torch.Tensor | Sequence[int]) -> list[int]:
    if isinstance(input_ids, torch.Tensor):
        t = input_ids.detach().cpu().to(torch.int64)
        if t.ndim == 2 and t.shape[0] == 1:
            t = t[0]
        elif t.ndim != 1:
            raise ValueError(f"Expected 1D or [1, seqlen] input_ids, got shape {tuple(t.shape)}")
        return [int(x) for x in t.tolist()]
    return [int(x) for x in input_ids]


def _normalize_grid_thw(
    grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None,
) -> list[tuple[int, int, int]]:
    if grid_thw is None:
        return []
    if isinstance(grid_thw, torch.Tensor):
        t = grid_thw.detach().cpu().to(torch.int64)
        if t.ndim == 1:
            if t.numel() == 0:
                return []
            if t.numel() % 3 != 0:
                raise ValueError(f"Expected flat grid_thw length divisible by 3, got {t.numel()}")
            t = t.view(-1, 3)
        elif t.ndim != 2 or t.shape[1] != 3:
            raise ValueError(f"Expected grid_thw shape [N, 3], got {tuple(t.shape)}")
        return [(int(a), int(b), int(c)) for a, b, c in t.tolist()]

    seq = list(grid_thw)
    if not seq:
        return []
    if isinstance(seq[0], (list, tuple, torch.Tensor)):
        rows: list[tuple[int, int, int]] = []
        for row in seq:
            vals = [int(x) for x in (row.tolist() if isinstance(row, torch.Tensor) else row)]
            if len(vals) != 3:
                raise ValueError(f"Expected 3 ints per grid_thw row, got {vals}")
            rows.append((vals[0], vals[1], vals[2]))
        return rows
    if len(seq) % 3 != 0:
        raise ValueError(f"Expected flat grid_thw length divisible by 3, got {len(seq)}")
    return [(int(seq[i]), int(seq[i + 1]), int(seq[i + 2])) for i in range(0, len(seq), 3)]


def compute_qwen3_5_rope_index(
    input_ids: torch.Tensor | Sequence[int],
    *,
    image_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
    video_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
    mm_token_type_ids: torch.Tensor | Sequence[int] | None = None,
    spatial_merge_size: int = 2,
    image_token_id: int = 248056,
    video_token_id: int = 248057,
) -> tuple[list[int], int]:
    token_ids = _normalize_token_ids(input_ids)
    if not token_ids:
        return [], 0
    if spatial_merge_size <= 0:
        raise ValueError(f"spatial_merge_size must be positive, got {spatial_merge_size}")

    image_grids = _normalize_grid_thw(image_grid_thw)
    expanded_video_grids: list[tuple[int, int, int]] = []
    for gt, gh, gw in _normalize_grid_thw(video_grid_thw):
        if gt <= 0 or gh <= 0 or gw <= 0:
            raise ValueError(f"Invalid video grid_thw entry {(gt, gh, gw)}")
        expanded_video_grids.extend([(1, gh, gw)] * gt)

    if mm_token_type_ids is None:
        token_types = [
            1 if tid == image_token_id else (2 if tid == video_token_id else 0)
            for tid in token_ids
        ]
    else:
        token_types = _normalize_token_ids(mm_token_type_ids)
        if len(token_types) != len(token_ids):
            raise ValueError(
                f"mm_token_type_ids length {len(token_types)} != input_ids length {len(token_ids)}"
            )

    grid_iters = {
        1: iter(image_grids),
        2: iter(expanded_video_grids),
    }
    pos_t: list[int] = []
    pos_h: list[int] = []
    pos_w: list[int] = []
    current_pos = 0

    for modality_type, group in itertools.groupby(enumerate(token_types), lambda x: x[1]):
        group_list = list(group)
        run_len = len(group_list)
        if modality_type == 0:
            coords = list(range(current_pos, current_pos + run_len))
            pos_t.extend(coords)
            pos_h.extend(coords)
            pos_w.extend(coords)
            current_pos += run_len
        elif modality_type in (1, 2):
            try:
                gt, gh, gw = next(grid_iters[modality_type])
            except StopIteration as exc:
                raise ValueError("Missing grid_thw entry for multimodal placeholder group") from exc
            if gt <= 0 or gh <= 0 or gw <= 0 or gh % spatial_merge_size != 0 or gw % spatial_merge_size != 0:
                raise ValueError(f"Invalid grid_thw {(gt, gh, gw)} for spatial_merge_size={spatial_merge_size}")
            llm_h = gh // spatial_merge_size
            llm_w = gw // spatial_merge_size
            if gt * llm_h * llm_w != run_len:
                raise ValueError(
                    f"Multimodal token run length {run_len} != expected {gt * llm_h * llm_w} for grid {(gt, gh, gw)}"
                )
            for ti in range(gt):
                t_val = current_pos + ti
                for hi in range(llm_h):
                    h_val = current_pos + hi
                    for wi in range(llm_w):
                        pos_t.append(t_val)
                        pos_h.append(h_val)
                        pos_w.append(current_pos + wi)
            current_pos += max(gh, gw) // spatial_merge_size
        else:
            raise ValueError(f"Unsupported mm_token_type_id: {modality_type}")

    for modality_type, it in grid_iters.items():
        if next(it, None) is not None:
            kind = "image" if modality_type == 1 else "video"
            raise ValueError(f"Unused {kind}_grid_thw entries after matching input_ids placeholders")

    max_pos = max(max(pos_t), max(pos_h), max(pos_w))
    rope_delta = (max_pos + 1) - len(token_ids)
    return pos_t + pos_h + pos_w, rope_delta


_VISION_GLOBAL_WEIGHT_MAP = {
    "model.visual.patch_embed.proj.weight": "patch_embed_w",
    "model.visual.patch_embed.proj.bias": "patch_embed_b",
    "model.visual.pos_embed.weight": "pos_embed_w",
    "model.visual.merger.norm.weight": "merger_norm_w",
    "model.visual.merger.norm.bias": "merger_norm_b",
    "model.visual.merger.linear_fc1.weight": "merger_fc1_w",
    "model.visual.merger.linear_fc1.bias": "merger_fc1_b",
    "model.visual.merger.linear_fc2.weight": "merger_fc2_w",
    "model.visual.merger.linear_fc2.bias": "merger_fc2_b",
}

_VISION_BLOCK_WEIGHT_MAP = {
    "norm1.weight": "norm1_w",
    "norm1.bias": "norm1_b",
    "norm2.weight": "norm2_w",
    "norm2.bias": "norm2_b",
    "attn.qkv.weight": "attn_qkv_w",
    "attn.qkv.bias": "attn_qkv_b",
    "attn.proj.weight": "attn_proj_w",
    "attn.proj.bias": "attn_proj_b",
    "mlp.linear_fc1.weight": "mlp_fc1_w",
    "mlp.linear_fc1.bias": "mlp_fc1_b",
    "mlp.linear_fc2.weight": "mlp_fc2_w",
    "mlp.linear_fc2.bias": "mlp_fc2_b",
}


def load_qwen3_5_weight_index(model_path: str | Path) -> Qwen3_5WeightIndex:
    model_path = Path(model_path)
    index_path = model_path / "model.safetensors.index.json"
    total_size = 0
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        metadata = data.get("metadata")
        if isinstance(metadata, dict):
            total_size = int(metadata.get("total_size", 0))

        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict):
            raise ValueError(f"Invalid weight_map in {index_path}")
    else:
        safetensor_paths = sorted(model_path.glob("*.safetensors"))
        if not safetensor_paths:
            raise FileNotFoundError(
                f"Neither model.safetensors.index.json nor *.safetensors found in {model_path}"
            )
        weight_map = {}
        for shard_path in safetensor_paths:
            total_size += shard_path.stat().st_size
            with safe_open(str(shard_path), framework="pt", device="cpu") as f:
                for key in f.keys():
                    weight_map[str(key)] = shard_path.name

    shard_files = tuple(sorted({str(v) for v in weight_map.values()}))
    language_model_weight_count = 0
    language_model_global_weight_count = 0
    vision_weight_count = 0
    mtp_weight_count = 0
    for key in weight_map:
        if key.startswith("model.language_model.layers."):
            language_model_weight_count += 1
        elif key.startswith("model.language_model."):
            language_model_global_weight_count += 1
        elif key.startswith("model.visual."):
            vision_weight_count += 1
        elif key.startswith("mtp."):
            mtp_weight_count += 1

    return Qwen3_5WeightIndex(
        total_size=total_size,
        shard_files=shard_files,
        weight_map={str(k): str(v) for k, v in weight_map.items()},
        language_model_weight_count=language_model_weight_count,
        language_model_global_weight_count=language_model_global_weight_count,
        vision_weight_count=vision_weight_count,
        mtp_weight_count=mtp_weight_count,
    )


class Qwen3_5:
    def __init__(
        self,
        model_path,
        device: DeviceType = DeviceType.CPU,
        *,
        load_vision: bool = True,
    ):
        model_path = Path(model_path)
        config = load_model_config(model_path)
        view = resolve_model_config(config)
        if not is_qwen3_5_config(view):
            raise UnsupportedModelConfigError(
                f"Model at {model_path} is not recognized as a Qwen3.5 model."
            )

        self.model_path = model_path
        self.device = device
        self.config_view = view
        self.meta = parse_qwen3_5_text_meta(view.text_config)
        self.vision_meta = parse_qwen3_5_vision_meta(view.raw_config)
        self.image_token_id = (
            self.vision_meta.image_token_id
            if self.vision_meta is not None
            else int(view.raw_config.get("image_token_id", 248056))
        )
        self.video_token_id = (
            self.vision_meta.video_token_id
            if self.vision_meta is not None
            else int(view.raw_config.get("video_token_id", 248057))
        )
        self.layers = tuple(
            Qwen3_5LayerSpec(index=i, layer_type=layer_type)
            for i, layer_type in enumerate(self.meta.layer_types)
        )
        self.weight_index = load_qwen3_5_weight_index(model_path)
        self._vision_enabled = bool(
            load_vision and self.vision_meta is not None and self.weight_index.vision_weight_count > 0
        )
        self.text_only = not self._vision_enabled
        self._validate_weight_index()
        self.runtime_meta = None
        self.runtime_model = None
        self.vision_runtime_meta = None
        self.vision_model = None
        self._runtime_weights_loaded = False
        self._init_runtime_model()

    def _init_runtime_model(self) -> None:
        runtime_meta = Qwen3_5Meta()
        runtime_meta.dtype = self.meta.dtype
        runtime_meta.nlayer = self.meta.nlayer
        runtime_meta.hs = self.meta.hs
        runtime_meta.nh = self.meta.nh
        runtime_meta.nkvh = self.meta.nkvh
        runtime_meta.dh = self.meta.dh
        runtime_meta.di = self.meta.di
        runtime_meta.maxseq = self.meta.maxseq
        runtime_meta.voc = self.meta.voc
        runtime_meta.epsilon = self.meta.epsilon
        runtime_meta.theta = self.meta.theta
        runtime_meta.end_token = self.meta.end_token
        runtime_meta.tie_word_embeddings = self.meta.tie_word_embeddings
        runtime_meta.full_attention_interval = self.meta.full_attention_interval
        runtime_meta.linear_num_key_heads = self.meta.linear_num_key_heads
        runtime_meta.linear_num_value_heads = self.meta.linear_num_value_heads
        runtime_meta.linear_key_head_dim = self.meta.linear_key_head_dim
        runtime_meta.linear_value_head_dim = self.meta.linear_value_head_dim
        runtime_meta.linear_conv_kernel_dim = self.meta.linear_conv_kernel_dim
        runtime_meta.partial_rotary_factor = self.meta.partial_rotary_factor
        runtime_meta.mrope_interleaved = self.meta.mrope_interleaved
        runtime_meta.mrope_section_t = self.meta.mrope_section[0]
        runtime_meta.mrope_section_h = self.meta.mrope_section[1]
        runtime_meta.mrope_section_w = self.meta.mrope_section[2]

        layer_type_map = {
            "linear_attention": Qwen3_5LayerType.LINEAR_ATTENTION,
            "full_attention": Qwen3_5LayerType.FULL_ATTENTION,
        }
        runtime_layer_types = [layer_type_map[layer.layer_type] for layer in self.layers]
        self.runtime_meta = runtime_meta
        self.runtime_model = Qwen3_5Model(runtime_meta, runtime_layer_types, self.device, 0)

        if self._vision_enabled and self.vision_meta is not None:
            vmeta = Qwen3_5VisionMeta()
            vmeta.dtype = self.vision_meta.dtype
            vmeta.depth = self.vision_meta.depth
            vmeta.hidden_size = self.vision_meta.hidden_size
            vmeta.intermediate_size = self.vision_meta.intermediate_size
            vmeta.num_heads = self.vision_meta.num_heads
            vmeta.in_channels = self.vision_meta.in_channels
            vmeta.patch_size = self.vision_meta.patch_size
            vmeta.temporal_patch_size = self.vision_meta.temporal_patch_size
            vmeta.spatial_merge_size = self.vision_meta.spatial_merge_size
            vmeta.out_hidden_size = self.vision_meta.out_hidden_size
            vmeta.num_position_embeddings = self.vision_meta.num_position_embeddings
            vmeta.layer_norm_eps = self.vision_meta.layer_norm_eps
            vmeta.rope_theta = self.vision_meta.rope_theta
            self.vision_runtime_meta = vmeta
            self.vision_model = Qwen3_5VisionModel(vmeta, self.device, 0)

    def _validate_weight_index(self) -> None:
        weight_map = self.weight_index.weight_map
        missing = []
        required_global = [
            "model.language_model.embed_tokens.weight",
            "model.language_model.norm.weight",
        ]
        for key in required_global:
            if key not in weight_map:
                missing.append(key)

        for layer in self.layers:
            layer_prefix = f"model.language_model.layers.{layer.index}."
            common = [
                layer_prefix + "input_layernorm.weight",
                layer_prefix + "post_attention_layernorm.weight",
                layer_prefix + "mlp.gate_proj.weight",
                layer_prefix + "mlp.up_proj.weight",
                layer_prefix + "mlp.down_proj.weight",
            ]
            if layer.layer_type == "full_attention":
                required = common + [
                    layer_prefix + "self_attn.q_proj.weight",
                    layer_prefix + "self_attn.k_proj.weight",
                    layer_prefix + "self_attn.v_proj.weight",
                    layer_prefix + "self_attn.o_proj.weight",
                    layer_prefix + "self_attn.q_norm.weight",
                    layer_prefix + "self_attn.k_norm.weight",
                ]
            elif layer.layer_type == "linear_attention":
                required = common + [
                    layer_prefix + "linear_attn.in_proj_qkv.weight",
                    layer_prefix + "linear_attn.in_proj_z.weight",
                    layer_prefix + "linear_attn.out_proj.weight",
                    layer_prefix + "linear_attn.in_proj_a.weight",
                    layer_prefix + "linear_attn.in_proj_b.weight",
                    layer_prefix + "linear_attn.norm.weight",
                    layer_prefix + "linear_attn.dt_bias",
                    layer_prefix + "linear_attn.A_log",
                    layer_prefix + "linear_attn.conv1d.weight",
                ]
            else:
                raise UnsupportedModelConfigError(
                    f"Unsupported Qwen3.5 layer type `{layer.layer_type}` in {self.model_path}."
                )

            for key in required:
                if key not in weight_map:
                    missing.append(key)

        if self._vision_enabled and self.vision_meta is not None:
            for key in _VISION_GLOBAL_WEIGHT_MAP:
                if key not in weight_map:
                    missing.append(key)
            for blk in range(self.vision_meta.depth):
                blk_prefix = f"model.visual.blocks.{blk}."
                for suffix in _VISION_BLOCK_WEIGHT_MAP:
                    key = blk_prefix + suffix
                    if key not in weight_map:
                        missing.append(key)

        if missing:
            preview = ", ".join(missing[:8])
            if len(missing) > 8:
                preview += f", ... (+{len(missing) - 8} more)"
            raise UnsupportedModelConfigError(
                f"Qwen3.5 checkpoint at {self.model_path} is missing expected weights: {preview}"
            )

    def summary(self) -> dict[str, Any]:
        layer_type_counts: dict[str, int] = {}
        for layer in self.layers:
            layer_type_counts[layer.layer_type] = layer_type_counts.get(layer.layer_type, 0) + 1

        return {
            "model_path": str(self.model_path),
            "text_only": self.text_only,
            "has_vision_tower": self.config_view.has_vision,
            "vision_loaded": self._vision_enabled and self._runtime_weights_loaded,
            "nlayer": self.meta.nlayer,
            "hidden_size": self.meta.hs,
            "num_attention_heads": self.meta.nh,
            "num_key_value_heads": self.meta.nkvh,
            "head_dim": self.meta.dh,
            "intermediate_size": self.meta.di,
            "vocab_size": self.meta.voc,
            "max_position_embeddings": self.meta.maxseq,
            "tie_word_embeddings": self.meta.tie_word_embeddings,
            "layer_type_counts": layer_type_counts,
            "shards": list(self.weight_index.shard_files),
            "weight_total_size": self.weight_index.total_size,
            "language_model_layer_weights": self.weight_index.language_model_weight_count,
            "language_model_global_weights": self.weight_index.language_model_global_weight_count,
            "vision_weights": self.weight_index.vision_weight_count,
            "mtp_weights": self.weight_index.mtp_weight_count,
        }

    def _load_shard(self, shard_name: str) -> dict[str, torch.Tensor]:
        shard_path = self.model_path / shard_name
        return safetensors_load_file(str(shard_path))

    def _to_wginfer_tensor(self, host_tensor: torch.Tensor, dtype: DataType | None = None) -> Tensor:
        host_tensor = host_tensor.detach().cpu().contiguous()
        if dtype is None:
            if host_tensor.dtype == torch.int64:
                dtype = DataType.I64
            else:
                if host_tensor.dtype != torch.bfloat16:
                    host_tensor = host_tensor.to(torch.bfloat16)
                dtype = DataType.BF16
        elif dtype == DataType.BF16 and host_tensor.dtype != torch.bfloat16:
            host_tensor = host_tensor.to(torch.bfloat16)
        elif dtype == DataType.F32 and host_tensor.dtype != torch.float32:
            host_tensor = host_tensor.to(torch.float32)
        elif dtype == DataType.F16 and host_tensor.dtype != torch.float16:
            host_tensor = host_tensor.to(torch.float16)

        tensor = Tensor(shape=list(host_tensor.shape), dtype=dtype, device=self.device)
        tensor.load(host_tensor.data_ptr())
        return tensor

    @staticmethod
    def _runtime_norm_weight_needs_offset(key: str) -> bool:
        if key == "model.language_model.norm.weight":
            return True
        return key.endswith((
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
        ))

    def _runtime_tensor_from_torch(
        self,
        tensor: torch.Tensor,
        *,
        add_one: bool = False,
        dtype: DataType | None = None,
    ) -> Tensor:
        host_tensor = tensor.detach().cpu().contiguous()
        if add_one:
            host_tensor = host_tensor.to(torch.float32) + 1.0
        return self._to_wginfer_tensor(host_tensor, dtype=dtype)

    def _load_runtime_weights(self) -> None:
        if self.runtime_model is None or self._runtime_weights_loaded:
            return

        loaded = 0
        vision_loaded = 0
        skipped = 0
        packed_storages: dict[tuple[str, int], Tensor] = {}
        torch_pack_dtypes = {
            DataType.BF16: torch.bfloat16,
            DataType.F16: torch.float16,
            DataType.F32: torch.float32,
        }
        pack_dtype = self.meta.dtype
        packed_specs: dict[str, tuple[str, str, int, int, int]] = {}
        if self.device == DeviceType.NVIDIA and pack_dtype in torch_pack_dtypes:
            di = int(self.meta.di)
            full_q_rows = int(self.meta.nh) * int(self.meta.dh) * 2
            full_kv_rows = int(self.meta.nkvh) * int(self.meta.dh)
            full_total = full_q_rows + 2 * full_kv_rows
            lin_key_dim = int(self.meta.linear_num_key_heads) * int(self.meta.linear_key_head_dim)
            lin_val_dim = int(self.meta.linear_num_value_heads) * int(self.meta.linear_value_head_dim)
            lin_qkv_rows = 2 * lin_key_dim + lin_val_dim
            lin_z_rows = lin_val_dim
            lin_ab_rows = int(self.meta.linear_num_value_heads)
            lin_total = lin_qkv_rows + lin_z_rows + 2 * lin_ab_rows
            packed_specs = {
                "mlp.gate_proj.weight": ("mlp", "mlp_gate_w", 0, di, 2 * di),
                "mlp.up_proj.weight": ("mlp", "mlp_up_w", di, 2 * di, 2 * di),
                "self_attn.q_proj.weight": ("full_qkv", "full_attn_q_w", 0, full_q_rows, full_total),
                "self_attn.k_proj.weight": (
                    "full_qkv",
                    "full_attn_k_w",
                    full_q_rows,
                    full_q_rows + full_kv_rows,
                    full_total,
                ),
                "self_attn.v_proj.weight": (
                    "full_qkv",
                    "full_attn_v_w",
                    full_q_rows + full_kv_rows,
                    full_total,
                    full_total,
                ),
                "linear_attn.in_proj_qkv.weight": ("lin_qkvzab", "linear_attn_qkv_w", 0, lin_qkv_rows, lin_total),
                "linear_attn.in_proj_z.weight": (
                    "lin_qkvzab",
                    "linear_attn_z_w",
                    lin_qkv_rows,
                    lin_qkv_rows + lin_z_rows,
                    lin_total,
                ),
                "linear_attn.in_proj_a.weight": (
                    "lin_qkvzab",
                    "linear_attn_a_w",
                    lin_qkv_rows + lin_z_rows,
                    lin_qkv_rows + lin_z_rows + lin_ab_rows,
                    lin_total,
                ),
                "linear_attn.in_proj_b.weight": (
                    "lin_qkvzab",
                    "linear_attn_b_w",
                    lin_qkv_rows + lin_z_rows + lin_ab_rows,
                    lin_total,
                    lin_total,
                ),
            }

        def set_global(name: str, tensor: torch.Tensor, *, add_one: bool = False) -> None:
            self.runtime_model.set_weight(name, self._runtime_tensor_from_torch(tensor, add_one=add_one))

        def set_layer(
            name: str,
            layer_idx: int,
            tensor: torch.Tensor,
            *,
            add_one: bool = False,
            dtype: DataType | None = None,
        ) -> None:
            self.runtime_model.set_layer_weight(
                name,
                layer_idx,
                self._runtime_tensor_from_torch(tensor, add_one=add_one, dtype=dtype),
            )

        for shard_name in self.weight_index.shard_files:
            shard = self._load_shard(shard_name)
            for key, tensor in shard.items():
                if key == "model.language_model.embed_tokens.weight":
                    set_global("in_embed", tensor)
                    loaded += 1
                    continue
                if key in {"lm_head.weight", "model.language_model.lm_head.weight"}:
                    set_global("out_embed", tensor)
                    loaded += 1
                    continue
                if key == "model.language_model.norm.weight":
                    set_global("out_norm_w", tensor, add_one=True)
                    loaded += 1
                    continue

                if self._vision_enabled and self.vision_model is not None and key.startswith("model.visual."):
                    if key in _VISION_GLOBAL_WEIGHT_MAP:
                        self.vision_model.set_weight(
                            _VISION_GLOBAL_WEIGHT_MAP[key],
                            self._runtime_tensor_from_torch(tensor, dtype=self.vision_meta.dtype),
                        )
                        vision_loaded += 1
                        continue
                    if key.startswith("model.visual.blocks."):
                        parts = key.split(".")
                        if len(parts) >= 5:
                            try:
                                blk_idx = int(parts[3])
                            except ValueError:
                                blk_idx = -1
                            blk_suffix = ".".join(parts[4:])
                            if 0 <= blk_idx < self.vision_meta.depth and blk_suffix in _VISION_BLOCK_WEIGHT_MAP:
                                self.vision_model.set_block_weight(
                                    _VISION_BLOCK_WEIGHT_MAP[blk_suffix],
                                    blk_idx,
                                    self._runtime_tensor_from_torch(tensor, dtype=self.vision_meta.dtype),
                                )
                                vision_loaded += 1
                                continue
                    skipped += 1
                    continue

                if not key.startswith("model.language_model.layers."):
                    skipped += 1
                    continue

                parts = key.split(".")
                if len(parts) < 5:
                    skipped += 1
                    continue

                try:
                    layer_idx = int(parts[3])
                except ValueError:
                    skipped += 1
                    continue
                if layer_idx < 0 or layer_idx >= self.meta.nlayer:
                    skipped += 1
                    continue

                suffix = ".".join(parts[4:])
                add_one = self._runtime_norm_weight_needs_offset(key)

                if suffix in packed_specs:
                    group, weight_name, start, end, total_rows = packed_specs[suffix]
                    key_group = (group, layer_idx)
                    if key_group not in packed_storages:
                        packed_storages[key_group] = Tensor(
                            shape=[total_rows, int(self.meta.hs)],
                            dtype=pack_dtype,
                            device=self.device,
                        )
                    view = packed_storages[key_group].slice(0, start, end)
                    if tuple(tensor.shape) != tuple(view.shape()):
                        raise ValueError(
                            f"Invalid {suffix} shape in layer {layer_idx}: {tuple(tensor.shape)} != {tuple(view.shape())}"
                        )
                    host = tensor.detach().cpu().to(dtype=torch_pack_dtypes[pack_dtype]).contiguous()
                    view.load(host.data_ptr())
                    self.runtime_model.set_layer_weight(weight_name, layer_idx, view)
                    loaded += 1
                    continue

                if suffix == "input_layernorm.weight":
                    set_layer("attn_norm_w", layer_idx, tensor, add_one=add_one)
                    loaded += 1
                    continue
                if suffix == "post_attention_layernorm.weight":
                    set_layer("mlp_norm_w", layer_idx, tensor, add_one=add_one)
                    loaded += 1
                    continue
                if suffix == "mlp.gate_proj.weight":
                    set_layer("mlp_gate_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "mlp.up_proj.weight":
                    set_layer("mlp_up_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "mlp.down_proj.weight":
                    set_layer("mlp_down_w", layer_idx, tensor)
                    loaded += 1
                    continue

                if suffix == "self_attn.q_proj.weight":
                    set_layer("full_attn_q_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "self_attn.k_proj.weight":
                    set_layer("full_attn_k_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "self_attn.v_proj.weight":
                    set_layer("full_attn_v_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "self_attn.o_proj.weight":
                    set_layer("full_attn_o_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "self_attn.q_norm.weight":
                    set_layer("full_attn_q_norm_w", layer_idx, tensor, add_one=True)
                    loaded += 1
                    continue
                if suffix == "self_attn.k_norm.weight":
                    set_layer("full_attn_k_norm_w", layer_idx, tensor, add_one=True)
                    loaded += 1
                    continue

                if suffix == "linear_attn.in_proj_qkv.weight":
                    set_layer("linear_attn_qkv_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.in_proj_z.weight":
                    set_layer("linear_attn_z_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.out_proj.weight":
                    set_layer("linear_attn_o_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.in_proj_a.weight":
                    set_layer("linear_attn_a_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.in_proj_b.weight":
                    set_layer("linear_attn_b_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.norm.weight":
                    set_layer("linear_attn_norm_w", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.dt_bias":
                    set_layer("linear_attn_dt_bias", layer_idx, tensor)
                    loaded += 1
                    continue
                if suffix == "linear_attn.A_log":
                    set_layer("linear_attn_a_log", layer_idx, tensor, dtype=DataType.F32)
                    loaded += 1
                    continue
                if suffix == "linear_attn.conv1d.weight":
                    set_layer("linear_attn_conv_w", layer_idx, tensor)
                    loaded += 1
                    continue

                skipped += 1

            del shard

        self._runtime_weights_loaded = True
        print(
            f"[wginfer] Qwen3.5 runtime weights ready. "
            f"llm_loaded={loaded}, vision_loaded={vision_loaded}, skipped={skipped}"
        )

    def _ensure_runtime_ready(self) -> None:
        if self.runtime_model is None:
            raise RuntimeError("Qwen3.5 runtime backend is unavailable; rebuild the C++ extension first.")
        self._load_runtime_weights()

    def load_weights(self) -> None:
        self._ensure_runtime_ready()

    def _to_device_2d_tensor(
        self,
        tensor_in: Tensor | torch.Tensor,
        expected_dtype: DataType,
        *,
        name: str = "tensor",
    ) -> Tensor:
        if isinstance(tensor_in, Tensor):
            if tensor_in.ndim() == 3 and tensor_in.shape()[0] == 1:
                return tensor_in.view(tensor_in.shape()[1], tensor_in.shape()[2])
            if tensor_in.ndim() != 2:
                raise ValueError(f"Expected 2D {name}, got shape {tensor_in.shape()}")
            return tensor_in

        if not isinstance(tensor_in, torch.Tensor):
            raise TypeError(f"{name} must be a wginfer.Tensor or torch.Tensor, got {type(tensor_in).__name__}")

        tensor = tensor_in.detach()
        if tensor.ndim == 3 and tensor.shape[0] == 1:
            tensor = tensor.squeeze(0)
        if tensor.ndim != 2:
            raise ValueError(f"Expected 2D {name}, got shape {tuple(tensor.shape)}")

        target_torch_dtype = {
            DataType.BF16: torch.bfloat16,
            DataType.F16: torch.float16,
            DataType.F32: torch.float32,
        }[expected_dtype]
        if tensor.dtype != target_torch_dtype:
            tensor = tensor.to(target_torch_dtype)

        matches_device = (
            (self.device == DeviceType.CPU and tensor.device.type == "cpu")
            or (self.device == DeviceType.NVIDIA and tensor.device.type == "cuda")
        )
        if matches_device:
            if not tensor.is_contiguous():
                tensor = tensor.contiguous()
            if tensor.device.type == "cuda":
                torch.cuda.current_stream(tensor.device).synchronize()
            return Tensor.from_dlpack(tensor)
        return self._to_wginfer_tensor(tensor, dtype=expected_dtype)

    def _prepare_runtime_embeds(self, inputs_embeds: Tensor | torch.Tensor) -> Tensor:
        return self._to_device_2d_tensor(inputs_embeds, self.meta.dtype, name="inputs_embeds")

    @staticmethod
    def _prepare_runtime_position_ids(
        position_ids: torch.Tensor | Sequence[int] | Sequence[Sequence[int]] | None,
        seqlen: int,
    ) -> list[int] | None:
        if position_ids is None:
            return None
        if isinstance(position_ids, torch.Tensor):
            pos = position_ids.detach().cpu().to(torch.int64)
            if pos.ndim == 3 and pos.shape[1] == 1:
                pos = pos[:, 0, :]
            if pos.ndim == 2:
                if tuple(pos.shape) != (3, seqlen):
                    raise ValueError(f"Expected position_ids shape (3, {seqlen}), got {tuple(pos.shape)}")
                return pos.reshape(-1).tolist()
            if pos.ndim == 1:
                if len(pos) != 3 * seqlen:
                    raise ValueError(f"Expected flat position_ids length {3 * seqlen}, got {len(pos)}")
                return pos.tolist()
            raise ValueError(f"Unsupported position_ids ndim {pos.ndim}")

        pos_seq = list(position_ids)
        if len(pos_seq) == 3 and isinstance(pos_seq[0], (list, tuple)):
            rows = [list(r) for r in pos_seq]
            if any(len(r) != seqlen for r in rows):
                raise ValueError(f"Expected 3 rows of length {seqlen} for position_ids")
            return [int(x) for r in rows for x in r]
        if len(pos_seq) != 3 * seqlen:
            raise ValueError(f"Expected flat position_ids length {3 * seqlen}, got {len(pos_seq)}")
        return [int(x) for x in pos_seq]

    def _decode_loop(
        self,
        first_token: int,
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        ignore_eos: bool,
    ):
        next_token = int(first_token)
        yield next_token

        for _ in range(max_new_tokens - 1):
            if not ignore_eos and next_token == self.meta.end_token:
                break
            next_token = int(
                self.runtime_model.infer(
                    [next_token],
                    int(top_k),
                    float(top_p),
                    float(temperature),
                )
            )
            yield next_token

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ) -> list[int]:
        generated = list(
            self.generate_stream(
                inputs,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                ignore_eos=ignore_eos,
            )
        )
        return list(inputs) + generated

    def generate_stream(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ):
        self._ensure_runtime_ready()
        prompt_tokens = list(inputs)
        if not prompt_tokens:
            return

        max_new_tokens = max(int(max_new_tokens), 1)
        self.runtime_model.reset_cache()

        first_token = int(
            self.runtime_model.infer(
                prompt_tokens,
                int(top_k),
                float(top_p),
                float(temperature),
            )
        )
        yield from self._decode_loop(
            first_token,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )

    def generate_from_embeds(
        self,
        inputs_embeds: Tensor | torch.Tensor,
        position_ids: torch.Tensor | Sequence[int] | Sequence[Sequence[int]] | None = None,
        rope_delta: int = 0,
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ) -> list[int]:
        return list(
            self.generate_stream_from_embeds(
                inputs_embeds,
                position_ids=position_ids,
                rope_delta=rope_delta,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                ignore_eos=ignore_eos,
            )
        )

    def generate_stream_from_embeds(
        self,
        inputs_embeds: Tensor | torch.Tensor,
        position_ids: torch.Tensor | Sequence[int] | Sequence[Sequence[int]] | None = None,
        rope_delta: int = 0,
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ):
        self._ensure_runtime_ready()
        embeds = self._prepare_runtime_embeds(inputs_embeds)
        seqlen = int(embeds.shape()[0])
        if seqlen == 0:
            return
        flat_pos = self._prepare_runtime_position_ids(position_ids, seqlen)
        max_new_tokens = max(int(max_new_tokens), 1)
        self.runtime_model.reset_cache()

        first_token = int(
            self.runtime_model.infer_embeds(
                embeds,
                flat_pos,
                int(rope_delta),
                int(top_k),
                float(top_p),
                float(temperature),
            )
        )
        yield from self._decode_loop(
            first_token,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            ignore_eos=ignore_eos,
        )

    def encode_vision(
        self,
        pixel_values: Tensor | torch.Tensor,
        grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int],
    ) -> Tensor:
        self._ensure_runtime_ready()
        if self.vision_model is None or self.vision_meta is None:
            raise RuntimeError("Qwen3.5 Vision Tower is not enabled for this model instance.")
        grids = _normalize_grid_thw(grid_thw)
        if not grids:
            raise ValueError("grid_thw must not be empty when encoding vision inputs.")
        flat_grid = [dim for row in grids for dim in row]
        pv = self._to_device_2d_tensor(pixel_values, self.vision_meta.dtype, name="pixel_values")
        return self.vision_model.forward(pv, flat_grid)

    def prepare_multimodal_inputs(
        self,
        input_ids: torch.Tensor | Sequence[int],
        *,
        pixel_values: Tensor | torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        pixel_values_videos: Tensor | torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        mm_token_type_ids: torch.Tensor | Sequence[int] | None = None,
        timings: dict[str, Any] | None = None,
    ) -> tuple[Tensor, list[int], int]:
        self._ensure_runtime_ready()
        prompt_tokens = _normalize_token_ids(input_ids)
        if not prompt_tokens:
            raise ValueError("input_ids must not be empty.")
        if pixel_values is not None and image_grid_thw is None:
            raise ValueError("image_grid_thw is required when pixel_values is provided.")
        if pixel_values_videos is not None and video_grid_thw is None:
            raise ValueError("video_grid_thw is required when pixel_values_videos is provided.")

        sync_cuda = timings is not None and self.device == DeviceType.NVIDIA
        if sync_cuda:
            torch.cuda.synchronize()
        t_vis0 = time.perf_counter()
        image_embeds = self.encode_vision(pixel_values, image_grid_thw) if pixel_values is not None else None
        video_embeds = (
            self.encode_vision(pixel_values_videos, video_grid_thw)
            if pixel_values_videos is not None
            else None
        )
        if sync_cuda:
            torch.cuda.synchronize()
        vision_ms = (time.perf_counter() - t_vis0) * 1000.0

        merge_size = self.vision_meta.spatial_merge_size if self.vision_meta is not None else 2
        flat_pos, rope_delta = compute_qwen3_5_rope_index(
            prompt_tokens,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            spatial_merge_size=merge_size,
            image_token_id=self.image_token_id,
            video_token_id=self.video_token_id,
        )

        if sync_cuda:
            torch.cuda.synchronize()
        t_scat0 = time.perf_counter()
        mm_embeds = self.runtime_model.build_multimodal_embeds(
            prompt_tokens,
            image_embeds,
            self.image_token_id if image_embeds is not None else -1,
            video_embeds,
            self.video_token_id if video_embeds is not None else -1,
        )
        if sync_cuda:
            torch.cuda.synchronize()
        scatter_ms = (time.perf_counter() - t_scat0) * 1000.0

        if timings is not None:
            timings["vision_ms"] = vision_ms
            timings["scatter_ms"] = scatter_ms
        return mm_embeds, flat_pos, rope_delta

    def generate_multimodal(
        self,
        input_ids: torch.Tensor | Sequence[int],
        *,
        pixel_values: Tensor | torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        pixel_values_videos: Tensor | torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        mm_token_type_ids: torch.Tensor | Sequence[int] | None = None,
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        ignore_eos: bool = False,
        timings: dict[str, Any] | None = None,
    ) -> list[int]:
        prompt_tokens = _normalize_token_ids(input_ids)
        generated = list(
            self.generate_multimodal_stream(
                prompt_tokens,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                pixel_values_videos=pixel_values_videos,
                video_grid_thw=video_grid_thw,
                mm_token_type_ids=mm_token_type_ids,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                ignore_eos=ignore_eos,
                timings=timings,
            )
        )
        return prompt_tokens + generated

    def generate_multimodal_stream(
        self,
        input_ids: torch.Tensor | Sequence[int],
        *,
        pixel_values: Tensor | torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        pixel_values_videos: Tensor | torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | Sequence[Sequence[int]] | Sequence[int] | None = None,
        mm_token_type_ids: torch.Tensor | Sequence[int] | None = None,
        max_new_tokens: int = 128,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        ignore_eos: bool = False,
        timings: dict[str, Any] | None = None,
    ):
        prompt_tokens = _normalize_token_ids(input_ids)
        if not prompt_tokens:
            return
        max_new_tokens = max(int(max_new_tokens), 1)

        if pixel_values is None and pixel_values_videos is None:
            if timings is not None:
                timings["vision_ms"] = 0.0
                timings["scatter_ms"] = 0.0
                t0 = time.perf_counter()
                stream_it = self.generate_stream(
                    prompt_tokens,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    ignore_eos=ignore_eos,
                )
                first = next(stream_it, None)
                if first is None:
                    return
                timings["prefill_ms"] = (time.perf_counter() - t0) * 1000.0
                yield first
                t_dec0 = time.perf_counter()
                dec_count = 0
                for tok in stream_it:
                    dec_count += 1
                    yield tok
                timings["decode_ms"] = (time.perf_counter() - t_dec0) * 1000.0
                timings["decode_tokens"] = dec_count
                return
            yield from self.generate_stream(
                prompt_tokens,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                ignore_eos=ignore_eos,
            )
            return

        mm_embeds, flat_pos, rope_delta = self.prepare_multimodal_inputs(
            prompt_tokens,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            pixel_values_videos=pixel_values_videos,
            video_grid_thw=video_grid_thw,
            mm_token_type_ids=mm_token_type_ids,
            timings=timings,
        )
        self.runtime_model.reset_cache()

        t_pre0 = time.perf_counter()
        first_token = int(
            self.runtime_model.infer_embeds(
                mm_embeds,
                flat_pos,
                int(rope_delta),
                int(top_k),
                float(top_p),
                float(temperature),
            )
        )
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0
        if timings is not None:
            timings["prefill_ms"] = prefill_ms
        yield first_token

        t_dec0 = time.perf_counter()
        dec_count = 0
        next_token = first_token
        for _ in range(max_new_tokens - 1):
            if not ignore_eos and next_token == self.meta.end_token:
                break
            next_token = int(
                self.runtime_model.infer(
                    [next_token],
                    int(top_k),
                    float(top_p),
                    float(temperature),
                )
            )
            dec_count += 1
            yield next_token
        if timings is not None:
            timings["decode_ms"] = (time.perf_counter() - t_dec0) * 1000.0
            timings["decode_tokens"] = dec_count
