from __future__ import annotations

from pathlib import Path

from .._wginfer.core import DeviceType
from ._config import ModelConfigView, UnsupportedModelConfigError
from .qwen2 import Qwen2, is_qwen2_config
from .qwen3_5 import Qwen3_5, is_qwen3_5_config


MODEL_REGISTRY = {
    "qwen2": Qwen2,
    "qwen3_5": Qwen3_5,
}


def supported_model_types() -> tuple[str, ...]:
    return tuple(sorted(MODEL_REGISTRY))


def infer_model_type(config: ModelConfigView) -> str:
    if is_qwen3_5_config(config):
        return "qwen3_5"
    if is_qwen2_config(config):
        return "qwen2"
    raise UnsupportedModelConfigError(
        f"Unsupported model config (model_type={config.model_type!r}, "
        f"text_model_type={config.text_model_type!r}, architectures={config.architectures!r}). "
        f"Supported families: {', '.join(supported_model_types())}."
    )


def get_model_class(model_type: str):
    try:
        return MODEL_REGISTRY[model_type]
    except KeyError as exc:
        options = ", ".join(supported_model_types())
        raise UnsupportedModelConfigError(
            f"Unsupported model_type `{model_type}`. Supported values: {options}."
        ) from exc


def create_model(model_type: str, model_path: str | Path, device: DeviceType = DeviceType.CPU, **model_options):
    model_cls = get_model_class(model_type)
    return model_cls(model_path, device, **model_options)
