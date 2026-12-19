from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

import torch
from safetensors.torch import load_file as safetensors_load_file

from .._wginfer.core import DataType
from .._wginfer.core import DeviceType
from .._wginfer.models import Qwen2BatchItem
from .._wginfer.models import Qwen2Meta
from .._wginfer.models import Qwen2Model
from ..core import Tensor
from ._config import ModelConfigView
from ._config import UnsupportedModelConfigError
from ._config import load_model_config
from ._config import resolve_model_config
from ._config import rope_theta_from_text_config


def is_qwen2_config(view: ModelConfigView) -> bool:
    candidates = {view.model_type, view.text_model_type}
    return any(candidate.startswith("qwen2") for candidate in candidates if candidate)


def ensure_qwen2_compatible(view: ModelConfigView, model_path: str | Path) -> None:
    reasons: list[str] = []
    if not is_qwen2_config(view):
        reasons.append(f"model family is {view.text_model_type or view.model_type or 'unknown'}")
    if view.has_vision:
        reasons.append("contains vision_config (multimodal wrapper)")
    if any(layer != "full_attention" for layer in view.layer_types):
        reasons.append("layer_types includes layers other than full_attention")
    if not reasons:
        return

    reason_text = "; ".join(reasons)
    raise UnsupportedModelConfigError(
        f"Model at {Path(model_path)} is not Qwen2-compatible: {reason_text}."
    )


class Qwen2:
    def __init__(self, model_path, device: DeviceType = DeviceType.CPU, *, kv_page_size=None, kv_pool_pages=0):
        """kv_page_size is in tokens (CPU/CUDA default 16, zero selects continuous K/V).
        kv_pool_pages sets the shared page count. By default the pool fits one full model context.
        """
        model_path = Path(model_path)
        self._device = device
        self._generating = False

        config = load_model_config(model_path)
        config_view = resolve_model_config(config)
        ensure_qwen2_compatible(config_view, model_path)
        text_config = config_view.text_config

        self.meta = Qwen2Meta()
        self.meta.dtype = DataType.BF16
        self.meta.nlayer = text_config.get("num_hidden_layers", text_config.get("num_layers", 0))
        self.meta.hs = text_config.get("hidden_size", 0)
        self.meta.nh = text_config.get("num_attention_heads", 0)
        self.meta.nkvh = text_config.get("num_key_value_heads", self.meta.nh)
        self.meta.dh = text_config.get("head_dim", self.meta.hs // self.meta.nh)
        if self.meta.dh == 0:
            self.meta.dh = self.meta.hs // self.meta.nh
        self.meta.di = text_config.get("intermediate_size", 0)
        self.meta.maxseq = text_config.get("max_position_embeddings", 32768)
        self.meta.voc = text_config.get("vocab_size", 0)
        self.meta.epsilon = text_config.get("rms_norm_eps", 1e-6)
        self.meta.theta = rope_theta_from_text_config(text_config, 1000000.0)
        raw_eos = text_config.get("eos_token_id", 151643)
        if isinstance(raw_eos, (list, tuple)):
            self.meta.end_token = int(raw_eos[0]) if raw_eos else 151643
        elif raw_eos is None:
            self.meta.end_token = 151643
        else:
            self.meta.end_token = int(raw_eos)

        self.model = Qwen2Model(self.meta, device, 0, kv_page_size, kv_pool_pages)
        self._paged = self.model.kv_pool_stats()["total_pages"] > 0
        self._load_weights(model_path)

    def _load_weights(self, model_path):
        safetensors_files = sorted(model_path.glob("*.safetensors"))
        if not safetensors_files:
            raise FileNotFoundError(f"No safetensors files found in {model_path}")

        print(f"[wginfer] Loading Qwen2 weights from: {model_path}")
        print(f"[wginfer] Found {len(safetensors_files)} safetensors")

        # Torch.tensor -->> wginfer.tensor
        def load_wginfer_tensor_from_torch(t: torch.Tensor) -> Tensor:
            t = t.detach().cpu()
            if t.dtype != torch.bfloat16:
                t = t.to(torch.bfloat16)
            t = t.contiguous()
            lt = Tensor(shape=list(t.shape), dtype=DataType.BF16, device=self._device)
            lt.load(t.data_ptr())
            return lt

        def set_field(name: str, t: torch.Tensor):
            self.model.set_weight(name, load_wginfer_tensor_from_torch(t))

        # Upload shards straight into their final device rows, including across file boundaries.
        packed = {}
        offsets = [0, self.meta.nh * self.meta.dh]
        kv_width = self.meta.nkvh * self.meta.dh
        offsets.extend((offsets[-1] + kv_width, offsets[-1] + 2 * kv_width))

        def load_projection(layer, projection, kind, host):
            if kind == "bias" and host.numel() == 0:
                return
            group = (layer, kind)
            idx = "qkv".index(projection)
            shape = (offsets[-1], self.meta.hs) if kind == "weight" else (offsets[-1],)
            if group not in packed:
                storage = Tensor(shape, dtype=DataType.BF16, device=self._device)
                if kind == "bias":
                    zeros = torch.zeros(shape, dtype=torch.bfloat16)
                    storage.load(zeros.data_ptr())
                    for j, name in enumerate("qkv"):
                        self.model.set_layer_weight(f"attn_{name}_b", layer, storage.slice(0, offsets[j], offsets[j+1]))
                packed[group] = storage
            view = packed[group].slice(0, offsets[idx], offsets[idx+1])
            if tuple(host.shape) != tuple(view.shape()):
                raise ValueError(f"Invalid {projection}_proj.{kind} shape in layer {layer}: {tuple(host.shape)}")
            host = host.to(dtype=torch.bfloat16, device="cpu").contiguous()
            view.load(host.data_ptr())
            if kind == "weight":
                self.model.set_layer_weight(f"attn_{projection}_w", layer, view)

        packed_names = {f"self_attn.{p}_proj.{kind}": (p, kind) for p in "qkv" for kind in ("weight", "bias")}
        packed_mlp = {}

        def load_mlp_projection(layer, proj, host):
            if layer not in packed_mlp:
                packed_mlp[layer] = Tensor((2 * self.meta.di, self.meta.hs), dtype=DataType.BF16, device=self._device)
            start = 0 if proj == "gate" else self.meta.di
            view = packed_mlp[layer].slice(0, start, start + self.meta.di)
            if tuple(host.shape) != tuple(view.shape()):
                raise ValueError(f"Invalid {proj}_proj.weight shape in layer {layer}: {tuple(host.shape)}")
            host = host.to(dtype=torch.bfloat16, device="cpu").contiguous()
            view.load(host.data_ptr())
            self.model.set_layer_weight(f"mlp_{proj}_w", layer, view)

        loaded = 0
        skipped = 0

        for file_idx, file in enumerate(safetensors_files):
            print(f"[wginfer] [{file_idx + 1}/{len(safetensors_files)}] reading {file.name}")
            weights_dict = safetensors_load_file(str(file))
            print(f"[wginfer]   tensors in shard: {len(weights_dict)}")

            for key, t in weights_dict.items():
                # global weight
                if key == "model.embed_tokens.weight":         
                    set_field("in_embed", t)
                    loaded += 1
                    continue
                if key == "lm_head.weight":
                    set_field("out_embed", t)
                    loaded += 1
                    continue
                if key == "model.norm.weight":
                    set_field("out_norm_w", t)
                    loaded += 1
                    continue

                # transfomer block
                if not key.startswith("model.layers."):
                    skipped += 1
                    continue

                parts = key.split(".")
                if len(parts) < 4:
                    skipped += 1
                    continue

                try:
                    layer_idx = int(parts[2])
                except ValueError:
                    skipped += 1
                    continue

                if layer_idx < 0 or layer_idx >= int(self.meta.nlayer):
                    skipped += 1
                    continue

                suffix = ".".join(parts[3:])
                if self._device == DeviceType.NVIDIA and suffix in packed_names:
                    load_projection(layer_idx, *packed_names[suffix], t)
                    loaded += 1
                    continue
                if self._device == DeviceType.NVIDIA and suffix in ("mlp.gate_proj.weight", "mlp.up_proj.weight"):
                    load_mlp_projection(layer_idx, "gate" if suffix.startswith("mlp.gate") else "up", t)
                    loaded += 1
                    continue
                lt = load_wginfer_tensor_from_torch(t)

                if suffix == "input_layernorm.weight":
                    self.model.set_layer_weight("attn_norm_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.q_proj.weight":
                    self.model.set_layer_weight("attn_q_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.q_proj.bias":
                    self.model.set_layer_weight("attn_q_b", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.k_proj.weight":
                    self.model.set_layer_weight("attn_k_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.k_proj.bias":
                    self.model.set_layer_weight("attn_k_b", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.v_proj.weight":
                    self.model.set_layer_weight("attn_v_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.v_proj.bias":
                    self.model.set_layer_weight("attn_v_b", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "self_attn.o_proj.weight":
                    self.model.set_layer_weight("attn_o_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "post_attention_layernorm.weight":
                    self.model.set_layer_weight("mlp_norm_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "mlp.gate_proj.weight":
                    self.model.set_layer_weight("mlp_gate_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "mlp.up_proj.weight":
                    self.model.set_layer_weight("mlp_up_w", layer_idx, lt)
                    loaded += 1
                    continue
                if suffix == "mlp.down_proj.weight":
                    self.model.set_layer_weight("mlp_down_w", layer_idx, lt)
                    loaded += 1
                    continue

                skipped += 1

            del weights_dict

        print(f"[wginfer] Done. loaded={loaded}, skipped={skipped}")

    def create_request(self):
        """Create an independent sequence using this model's weights."""
        return self.model.create_request()

    def infer_batch(self, items: Sequence[Qwen2BatchItem]) -> list[int]:
        """Run a ragged/mixed batch of Qwen2BatchItem entries."""
        return self.model.infer_batch(list(items))

    def load_weights(self) -> None:
        return None

    @contextmanager
    def _generation_request(self):
        if self._paged or self._generating:
            request = self.create_request()
            try:
                yield request
            finally:
                request.reset_cache()
            return
        self._generating = True
        try:
            self.model.reset_cache()
            yield self.model
        finally:
            self._generating = False

    def generate(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ):
        generated = self.generate_stream(inputs, max_new_tokens, top_k, top_p, temperature, ignore_eos=ignore_eos)
        return list(inputs) + list(generated)

    def generate_stream(
        self,
        inputs: Sequence[int],
        max_new_tokens: int = None,
        top_k: int = 1,
        top_p: float = 1.0,
        temperature: float = 1.0,
        *,
        ignore_eos: bool = False,
    ):
        with self._generation_request() as request:
            if len(inputs) == 0:
                return
            limit = 128 if max_new_tokens is None else max(int(max_new_tokens), 1)
            tokens = list(inputs)
            for _ in range(limit):
                token = request.infer(tokens, int(top_k), float(top_p), float(temperature))
                yield token
                if not ignore_eos and token == self.meta.end_token:
                    break
                tokens = [token]
