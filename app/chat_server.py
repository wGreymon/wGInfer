import argparse
import asyncio
import base64
from contextlib import asynccontextmanager
import io
import json
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, AsyncIterator, Dict, Iterable, List, Literal, Optional, Sequence

import numpy as np
from PIL import Image, ImageSequence

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependencies for chat server. Install with:\n"
        "  pip install fastapi uvicorn pydantic"
    ) from exc

from transformers import AutoProcessor, AutoTokenizer

# Prefer local python package source under repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import wginfer
from wginfer.engine import ContinuousBatchingEngine, EngineConfig, SamplingParams

UI_HTML_PATH = Path(__file__).with_name("chat_web.html")
_SENTINEL = object()


class _IncrementalDecoder:
    def __init__(self, tokenizer: Any):
        self._tokenizer = tokenizer
        self._prefix_ids: List[int] = []
        self._pending_ids: List[int] = []
        self._prefix_text = ""

    def push(self, token_id: int) -> str:
        self._pending_ids.append(int(token_id))
        window_text = self._tokenizer.decode(
            self._prefix_ids + self._pending_ids, skip_special_tokens=True
        )
        if window_text.endswith("\ufffd"):
            return ""
        if window_text.startswith(self._prefix_text):
            delta = window_text[len(self._prefix_text) :]
        else:
            # Fallback for rare decode normalization mismatch.
            delta = self._tokenizer.decode(self._pending_ids, skip_special_tokens=True)
        self._prefix_ids = (self._prefix_ids + self._pending_ids)[-4:]
        self._pending_ids.clear()
        self._prefix_text = self._tokenizer.decode(self._prefix_ids, skip_special_tokens=True)
        return delta

    def flush(self) -> str:
        if not self._pending_ids:
            return ""
        window_text = self._tokenizer.decode(
            self._prefix_ids + self._pending_ids, skip_special_tokens=True
        )
        if window_text.startswith(self._prefix_text):
            delta = window_text[len(self._prefix_text) :]
        else:
            delta = self._tokenizer.decode(self._pending_ids, skip_special_tokens=True)
        self._pending_ids.clear()
        return delta


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: Any = ""


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage] = Field(..., min_length=1)
    stream: bool = False
    top_k: int = Field(default=1, ge=0)
    top_p: float = Field(default=1.0, gt=0.0, le=1.0)
    temperature: float = Field(default=1.0, ge=0.0)
    max_tokens: Optional[int] = Field(default=None, ge=1)
    max_new_tokens: Optional[int] = Field(default=None, ge=1)
    chat_template_kwargs: Optional[Dict[str, Any]] = None


def wginfer_device(device_name: str):
    if device_name == "cpu":
        return wginfer.core.DeviceType.CPU
    if device_name == "nvidia":
        return wginfer.core.DeviceType.NVIDIA
    if device_name == "metax":
        return wginfer.core.DeviceType.METAX
    raise ValueError(f"Unsupported device name: {device_name}")


def parse_message_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
                continue
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text", "")
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    if content is None:
        return ""
    return str(content)


def normalize_messages(raw_messages: Sequence[ChatMessage]) -> List[Dict[str, str]]:
    return [{"role": item.role, "content": parse_message_content(item.content)} for item in raw_messages]


_MULTIMODAL_PART_TYPES = {"image_url", "image", "video", "video_url"}


def has_multimodal_content(raw_messages: Sequence[ChatMessage]) -> bool:
    for msg in raw_messages:
        if isinstance(msg.content, list):
            for item in msg.content:
                if isinstance(item, dict) and item.get("type") in _MULTIMODAL_PART_TYPES:
                    return True
    return False


def _load_media_bytes(url_str: str) -> bytes:
    src = url_str.strip()
    if not src:
        raise ValueError("Empty media source")
    if src.startswith("data:"):
        header, sep, payload = src.partition(",")
        if not sep:
            raise ValueError("Invalid data URI: missing comma separator")
        try:
            if ";base64" in header.lower():
                return base64.b64decode(payload, validate=True)
            return urllib.parse.unquote_to_bytes(payload)
        except Exception as exc:
            raise ValueError(f"Failed to decode data URI: {exc}") from exc
    if src.startswith("file://"):
        parsed = urllib.parse.urlparse(src)
        local_path = Path(urllib.parse.unquote(parsed.path)).expanduser()
        if not local_path.is_file():
            raise ValueError(f"Media file not found: {local_path}")
        return local_path.read_bytes()
    if src.startswith(("http://", "https://")):
        try:
            with urllib.request.urlopen(src, timeout=15) as resp:
                return resp.read()
        except Exception as exc:
            raise ValueError(f"Failed to fetch media URL: {exc}") from exc
    local_path = Path(src).expanduser()
    if not local_path.is_file():
        raise ValueError(f"Unsupported or missing media source: {src}")
    return local_path.read_bytes()


def _cap_image_pixels(img: Image.Image, max_pixels: int) -> Image.Image:
    if max_pixels <= 0 or img.width * img.height <= max_pixels:
        return img
    scale = (max_pixels / float(img.width * img.height)) ** 0.5
    new_w = max(1, int(img.width * scale))
    new_h = max(1, int(img.height * scale))
    resample = getattr(Image, "Resampling", Image).BILINEAR
    return img.resize((new_w, new_h), resample=resample)


def _load_pil_image(source: Any, max_image_pixels: int = 0) -> Image.Image:
    if isinstance(source, Image.Image):
        return _cap_image_pixels(source.convert("RGB"), max_image_pixels)
    if isinstance(source, dict) and "url" in source:
        source = source["url"]
    if not isinstance(source, str):
        raise ValueError(f"Unsupported image source type: {type(source).__name__}")
    raw_bytes = _load_media_bytes(source)
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            return _cap_image_pixels(img.convert("RGB"), max_image_pixels)
    except Exception as exc:
        raise ValueError(f"Failed to decode image payload: {exc}") from exc


def _resize_frames_to_match(frames: List[Image.Image]) -> np.ndarray:
    target_size = frames[0].size
    resample = getattr(Image, "Resampling", Image).BILINEAR
    arrays = []
    for frame in frames:
        if frame.size != target_size:
            frame = frame.resize(target_size, resample=resample)
        arrays.append(np.asarray(frame, dtype=np.uint8))
    return np.ascontiguousarray(np.stack(arrays, axis=0), dtype=np.uint8)


def _load_video_frames(source: Any) -> np.ndarray:
    if isinstance(source, np.ndarray):
        if source.ndim != 4 or source.shape[0] == 0 or source.shape[-1] != 3:
            raise ValueError(f"Expected non-empty [T, H, W, 3] video array, got shape {tuple(source.shape)}")
        return np.ascontiguousarray(source, dtype=np.uint8)
    if isinstance(source, dict) and "url" in source:
        source = source["url"]
    if isinstance(source, (list, tuple)):
        if not source:
            raise ValueError("Video frame list must not be empty")
        frames = [_load_pil_image(frame_src) for frame_src in source]
        return _resize_frames_to_match(frames)
    if isinstance(source, str):
        raw_bytes = _load_media_bytes(source)
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                frames = [frame.convert("RGB") for frame in ImageSequence.Iterator(img)]
        except Exception as exc:
            raise ValueError(f"Failed to decode animated video payload: {exc}") from exc
        if not frames:
            raise ValueError("Decoded video payload contains zero frames")
        return _resize_frames_to_match(frames)
    raise ValueError(f"Unsupported video source type: {type(source).__name__}")


def normalize_multimodal_messages(
    raw_messages: Sequence[ChatMessage],
    max_image_pixels: int = 0,
) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for msg in raw_messages:
        content = msg.content
        if isinstance(content, str):
            parts: List[Dict[str, Any]] = [{"type": "text", "text": content}]
        elif isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, str):
                    parts.append({"type": "text", "text": item})
                    continue
                if not isinstance(item, dict):
                    raise ValueError(f"Unsupported content item type: {type(item).__name__}")
                part_type = item.get("type")
                if part_type == "text":
                    text = item.get("text", "")
                    parts.append({"type": "text", "text": "" if text is None else str(text)})
                elif part_type in ("image_url", "image"):
                    src = item.get("image_url") if part_type == "image_url" else item.get("image")
                    if src is None:
                        raise ValueError(f"Missing `{part_type}` field in image content part")
                    parts.append({"type": "image", "image": _load_pil_image(src, max_image_pixels=max_image_pixels)})
                elif part_type in ("video", "video_url"):
                    src = item.get("video_url") if part_type == "video_url" else item.get("video")
                    if src is None:
                        raise ValueError(f"Missing `{part_type}` field in video content part")
                    parts.append({"type": "video", "video": _load_video_frames(src)})
                else:
                    raise ValueError(f"Unsupported multimodal content part type: {part_type}")
        elif content is None:
            parts = [{"type": "text", "text": ""}]
        else:
            parts = [{"type": "text", "text": str(content)}]
        normalized.append({"role": msg.role, "content": parts})
    return normalized


class ChatEngine:
    def __init__(
        self,
        model_path: str,
        device: str,
        model_type: str,
        max_image_pixels: int = 1003520,
        *,
        kv_page_size: Optional[int] = None,
        kv_pool_pages: int = 0,
        max_batch_size: int = 32,
        max_num_batched_tokens: int = 1024,
        chunked_prefill_size: int = 512,
        enable_continuous_batching: bool = True,
    ):
        self.model_path = model_path
        self.device_name = device
        self.model_type = model_type
        self.max_image_pixels = max(0, int(max_image_pixels))
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        model_kwargs: Dict[str, Any] = {}
        if model_type == "qwen2":
            model_kwargs["kv_page_size"] = kv_page_size
            model_kwargs["kv_pool_pages"] = kv_pool_pages
        self.model = wginfer.models.create_model(
            model_type, model_path, wginfer_device(device), **model_kwargs
        )
        if hasattr(self.model, "load_weights"):
            self.model.load_weights()
        self.processor = None
        if hasattr(self.model, "generate_multimodal") and not getattr(self.model, "text_only", True):
            self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
            if self.max_image_pixels > 0 and isinstance(
                getattr(getattr(self.processor, "image_processor", None), "size", None), dict
            ):
                self.processor.image_processor.size["longest_edge"] = self.max_image_pixels
        self._infer_lock = threading.Lock()
        self._scheduler: Optional[ContinuousBatchingEngine] = None
        if (
            enable_continuous_batching
            and model_type == "qwen2"
            and hasattr(self.model, "infer_batch")
        ):
            self._scheduler = ContinuousBatchingEngine(
                self.model,
                EngineConfig(
                    max_batch_size=max_batch_size,
                    max_num_batched_tokens=max_num_batched_tokens,
                    chunked_prefill_size=chunked_prefill_size,
                ),
            )
            self._scheduler.start()

    def close(self) -> None:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is not None:
            scheduler.stop()

    def engine_stats(self) -> Dict[str, Any]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is None:
            return {"continuous_batching": False}
        data = dict(scheduler.stats())
        data["continuous_batching"] = True
        return data

    def supports_multimodal(self) -> bool:
        return (
            getattr(self, "processor", None) is not None
            and hasattr(self.model, "generate_multimodal")
            and not getattr(self.model, "text_only", False)
        )

    def _build_inputs(
        self,
        messages: List[Dict[str, str]],
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> List[int]:
        kwargs = chat_template_kwargs or {}
        if kwargs:
            prompt = self.tokenizer.apply_chat_template(
                conversation=messages,
                add_generation_prompt=True,
                tokenize=False,
                **kwargs,
            )
        else:
            prompt = self.tokenizer.apply_chat_template(
                conversation=messages,
                add_generation_prompt=True,
                tokenize=False,
            )
        return self.tokenizer.encode(prompt)

    def _build_multimodal_inputs(
        self,
        messages: List[Dict[str, Any]],
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        processor = getattr(self, "processor", None)
        if not self.supports_multimodal() or processor is None:
            raise ValueError("Loaded model does not support multimodal inputs.")
        kwargs = chat_template_kwargs or {}
        if kwargs:
            return processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
                **kwargs,
            )
        return processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )

    def _finish_reason(self, completion_ids: List[int], max_new_tokens: int) -> str:
        end_token = getattr(getattr(self.model, "meta", None), "end_token", None)
        hit_eos = (
            bool(completion_ids)
            and end_token is not None
            and int(completion_ids[-1]) == int(end_token)
        )
        if hit_eos or len(completion_ids) < max_new_tokens:
            return "stop"
        return "length"

    def _stream_decode_tokens(
        self,
        token_iter: Iterable[int],
        prompt_tokens: int,
        max_new_tokens: int,
    ) -> Iterable[Dict[str, Any]]:
        generated_ids: List[int] = []
        decoder = _IncrementalDecoder(self.tokenizer)

        for token_id in token_iter:
            tid = int(token_id)
            generated_ids.append(tid)
            delta = decoder.push(tid)
            if delta:
                yield {
                    "delta": delta,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": len(generated_ids),
                }

        tail = decoder.flush()
        if tail:
            yield {
                "delta": tail,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": len(generated_ids),
            }

        yield {
            "delta": "",
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(generated_ids),
            "finish_reason": self._finish_reason(generated_ids, max_new_tokens),
        }

    def generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        *,
        is_multimodal: bool = False,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is not None and not is_multimodal:
            input_ids = self._build_inputs(messages, chat_template_kwargs=chat_template_kwargs)
            handle = scheduler.submit(
                input_ids,
                SamplingParams(
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                ),
            )
            res = handle.result()
            completion_text = self.tokenizer.decode(res.generated_ids, skip_special_tokens=True)
            return {
                "text": completion_text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "finish_reason": res.finish_reason,
            }

        with self._infer_lock:
            if is_multimodal:
                mm_inputs = self._build_multimodal_inputs(
                    messages, chat_template_kwargs=chat_template_kwargs
                )
                input_ids = mm_inputs["input_ids"]
                prompt_tokens = (
                    int(input_ids.shape[1])
                    if hasattr(input_ids, "shape") and len(input_ids.shape) == 2
                    else len(input_ids)
                )
                out_ids = self.model.generate_multimodal(
                    input_ids,
                    pixel_values=mm_inputs.get("pixel_values"),
                    image_grid_thw=mm_inputs.get("image_grid_thw"),
                    pixel_values_videos=mm_inputs.get("pixel_values_videos"),
                    video_grid_thw=mm_inputs.get("video_grid_thw"),
                    mm_token_type_ids=mm_inputs.get("mm_token_type_ids"),
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )
            else:
                input_ids = self._build_inputs(
                    messages, chat_template_kwargs=chat_template_kwargs
                )
                prompt_tokens = len(input_ids)
                out_ids = self.model.generate(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )
        completion_ids = [int(t) for t in out_ids[prompt_tokens:]]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return {
            "text": completion_text,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": len(completion_ids),
            "finish_reason": self._finish_reason(completion_ids, max_new_tokens),
        }

    async def agenerate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        *,
        is_multimodal: bool = False,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is not None and not is_multimodal:
            input_ids = self._build_inputs(messages, chat_template_kwargs=chat_template_kwargs)
            handle = scheduler.submit(
                input_ids,
                SamplingParams(
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                ),
            )
            res = await handle.aresult()
            completion_text = self.tokenizer.decode(res.generated_ids, skip_special_tokens=True)
            return {
                "text": completion_text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "finish_reason": res.finish_reason,
            }
        return await asyncio.to_thread(
            self.generate,
            messages,
            max_new_tokens,
            top_k,
            top_p,
            temperature,
            is_multimodal=is_multimodal,
            chat_template_kwargs=chat_template_kwargs,
        )

    def stream_generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        *,
        is_multimodal: bool = False,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Iterable[Dict[str, Any]]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is not None and not is_multimodal:
            input_ids = self._build_inputs(messages, chat_template_kwargs=chat_template_kwargs)
            handle = scheduler.submit(
                input_ids,
                SamplingParams(
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                ),
            )
            prompt_tokens = len(input_ids)
            comp_tokens = 0
            finish_reason = "stop"
            decoder = _IncrementalDecoder(self.tokenizer)
            try:
                for item in handle:
                    if item.token_id is not None:
                        comp_tokens = item.completion_tokens
                        delta = decoder.push(item.token_id)
                        if delta:
                            yield {
                                "delta": delta,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": comp_tokens,
                            }
                    if item.finish_reason is not None:
                        finish_reason = item.finish_reason
                tail = decoder.flush()
                if tail:
                    yield {
                        "delta": tail,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                    }
                yield {
                    "delta": "",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "finish_reason": finish_reason,
                }
            finally:
                handle.cancel()
            return

        with self._infer_lock:
            if is_multimodal:
                mm_inputs = self._build_multimodal_inputs(
                    messages, chat_template_kwargs=chat_template_kwargs
                )
                input_ids = mm_inputs["input_ids"]
                prompt_tokens = (
                    int(input_ids.shape[1])
                    if hasattr(input_ids, "shape") and len(input_ids.shape) == 2
                    else len(input_ids)
                )
                token_iter = self.model.generate_multimodal_stream(
                    input_ids,
                    pixel_values=mm_inputs.get("pixel_values"),
                    image_grid_thw=mm_inputs.get("image_grid_thw"),
                    pixel_values_videos=mm_inputs.get("pixel_values_videos"),
                    video_grid_thw=mm_inputs.get("video_grid_thw"),
                    mm_token_type_ids=mm_inputs.get("mm_token_type_ids"),
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )
            else:
                input_ids = self._build_inputs(
                    messages, chat_template_kwargs=chat_template_kwargs
                )
                prompt_tokens = len(input_ids)
                token_iter = self.model.generate_stream(
                    input_ids,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                )

            yield from self._stream_decode_tokens(
                token_iter, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens
            )

    async def astream_generate(
        self,
        messages: List[Dict[str, Any]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
        *,
        is_multimodal: bool = False,
        chat_template_kwargs: Optional[Dict[str, Any]] = None,
    ) -> AsyncIterator[Dict[str, Any]]:
        scheduler = getattr(self, "_scheduler", None)
        if scheduler is not None and not is_multimodal:
            input_ids = self._build_inputs(messages, chat_template_kwargs=chat_template_kwargs)
            handle = scheduler.submit(
                input_ids,
                SamplingParams(
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                ),
            )
            prompt_tokens = len(input_ids)
            comp_tokens = 0
            finish_reason = "stop"
            decoder = _IncrementalDecoder(self.tokenizer)
            try:
                async for item in handle.aiter():
                    if item.token_id is not None:
                        comp_tokens = item.completion_tokens
                        delta = decoder.push(item.token_id)
                        if delta:
                            yield {
                                "delta": delta,
                                "prompt_tokens": prompt_tokens,
                                "completion_tokens": comp_tokens,
                            }
                    if item.finish_reason is not None:
                        finish_reason = item.finish_reason
                tail = decoder.flush()
                if tail:
                    yield {
                        "delta": tail,
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": comp_tokens,
                    }
                yield {
                    "delta": "",
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": comp_tokens,
                    "finish_reason": finish_reason,
                }
            finally:
                handle.cancel()
            return

        gen = self.stream_generate(
            messages=messages,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            is_multimodal=is_multimodal,
            chat_template_kwargs=chat_template_kwargs,
        )
        it = iter(gen)
        try:
            while True:
                item = await asyncio.to_thread(next, it, _SENTINEL)
                if item is _SENTINEL:
                    return
                yield item  # type: ignore[misc]
        finally:
            if hasattr(gen, "close"):
                gen.close()


def create_app(engine: ChatEngine, served_model_name: str) -> FastAPI:
    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if hasattr(engine, "close"):
                engine.close()

    app = FastAPI(title="wGInfer Chat Server", version="0.2.0", lifespan=lifespan)

    @app.get("/")
    def chat_web() -> Any:
        if not UI_HTML_PATH.exists():
            raise HTTPException(status_code=404, detail="chat_web.html not found")
        return FileResponse(
            UI_HTML_PATH,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
                "Expires": "0",
            },
        )

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok"}

    @app.get("/v1/engine/stats")
    def engine_stats() -> Dict[str, Any]:
        if hasattr(engine, "engine_stats"):
            return engine.engine_stats()
        return {"continuous_batching": False}

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": served_model_name,
                    "object": "model",
                    "owned_by": "wginfer",
                }
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(payload: ChatCompletionRequest) -> Any:
        is_mm = has_multimodal_content(payload.messages)
        if is_mm:
            if not engine.supports_multimodal():
                raise HTTPException(
                    status_code=400,
                    detail="Loaded model does not support multimodal inputs.",
                )
            try:
                messages: List[Dict[str, Any]] = normalize_multimodal_messages(
                    payload.messages,
                    max_image_pixels=getattr(engine, "max_image_pixels", 0),
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        else:
            messages = normalize_messages(payload.messages)
        max_new_tokens = payload.max_tokens if payload.max_tokens is not None else (
            payload.max_new_tokens if payload.max_new_tokens is not None else 128
        )
        model_name = payload.model if payload.model is not None else served_model_name
        top_k, top_p, temperature = (
            (1, 1.0, 1.0)
            if payload.temperature == 0.0
            else (payload.top_k, payload.top_p, payload.temperature)
        )

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not payload.stream:
            try:
                result = await engine.agenerate(
                    messages=messages,
                    max_new_tokens=max_new_tokens,
                    top_k=top_k,
                    top_p=top_p,
                    temperature=temperature,
                    is_multimodal=is_mm,
                    chat_template_kwargs=payload.chat_template_kwargs,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            response_obj = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result["text"]},
                        "finish_reason": result["finish_reason"],
                    }
                ],
                "usage": {
                    "prompt_tokens": result["prompt_tokens"],
                    "completion_tokens": result["completion_tokens"],
                    "total_tokens": result["prompt_tokens"] + result["completion_tokens"],
                },
            }
            return JSONResponse(response_obj)

        async def stream_iter():
            first_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

            final_info = None
            async for item in engine.astream_generate(
                messages=messages,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                is_multimodal=is_mm,
                chat_template_kwargs=payload.chat_template_kwargs,
            ):
                if "finish_reason" in item:
                    final_info = item
                    break
                delta_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": item["delta"]},
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(delta_chunk, ensure_ascii=False)}\n\n"

            finish_reason = final_info["finish_reason"] if final_info is not None else "stop"
            finish_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }
            yield f"data: {json.dumps(finish_chunk, ensure_ascii=False)}\n\n"

            if final_info is not None:
                usage_chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "usage": {
                        "prompt_tokens": final_info["prompt_tokens"],
                        "completion_tokens": final_info["completion_tokens"],
                        "total_tokens": (
                            final_info["prompt_tokens"] + final_info["completion_tokens"]
                        ),
                    },
                    "choices": [],
                }
                yield f"data: {json.dumps(usage_chunk, ensure_ascii=False)}\n\n"

            yield "data: [DONE]\n\n"

        return StreamingResponse(stream_iter(), media_type="text/event-stream")

    return app


def parse_args():
    parser = argparse.ArgumentParser(description="wGInfer OpenAI-style Chat Server")
    parser.add_argument("--model", required=True, type=str, help="Path to model directory")
    parser.add_argument("--model-type", default="qwen2", choices=wginfer.models.supported_model_types(), type=str)
    parser.add_argument("--device", default="cpu", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--host", default="127.0.0.1", type=str)
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--served-model-name", default=None, type=str)
    parser.add_argument("--max-image-pixels", default=1003520, type=int, help="Cap input image pixel count (0 disables cap)")
    parser.add_argument("--kv-page-size", default=None, type=int, help="KV cache page size in tokens (Qwen2)")
    parser.add_argument("--kv-pool-pages", default=0, type=int, help="Total shared KV pool pages (0 = auto)")
    parser.add_argument("--max-batch-size", default=32, type=int, help="Max concurrent requests in one batch")
    parser.add_argument("--max-num-batched-tokens", default=1024, type=int, help="Max tokens scheduled per iteration")
    parser.add_argument("--chunked-prefill-size", default=512, type=int, help="Max prompt tokens per chunked prefill step")
    parser.add_argument("--disable-continuous-batching", action="store_true", help="Disable continuous batching scheduler")
    return parser.parse_args()


def main():
    args = parse_args()
    served_model_name = args.served_model_name or f"wginfer-{args.model_type}"
    engine = ChatEngine(
        model_path=args.model,
        device=args.device,
        model_type=args.model_type,
        max_image_pixels=args.max_image_pixels,
        kv_page_size=args.kv_page_size,
        kv_pool_pages=args.kv_pool_pages,
        max_batch_size=args.max_batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        chunked_prefill_size=args.chunked_prefill_size,
        enable_continuous_batching=not args.disable_continuous_batching,
    )
    app = create_app(engine, served_model_name=served_model_name)

    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "Missing uvicorn. Install with:\n"
            "  pip install uvicorn"
        ) from exc

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
