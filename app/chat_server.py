import argparse
import json
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Iterable, List, Literal, Optional, Sequence

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
    from pydantic import BaseModel, Field
except ModuleNotFoundError as exc:
    raise SystemExit(
        "Missing dependencies for chat server. Install with:\n"
        "  pip install fastapi uvicorn pydantic"
    ) from exc

from transformers import AutoTokenizer

# Prefer local python package source under repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import wginfer

UI_HTML_PATH = Path(__file__).with_name("chat_web.html")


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


class ChatEngine:
    def __init__(self, model_path: str, device: str, model_type: str):
        self.model_path = model_path
        self.device_name = device
        self.model_type = model_type
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = wginfer.models.create_model(model_type, model_path, wginfer_device(device))
        if hasattr(self.model, "load_weights"):
            self.model.load_weights()
        self._infer_lock = threading.Lock()

    def _build_inputs(self, messages: List[Dict[str, str]]) -> List[int]:
        prompt = self.tokenizer.apply_chat_template(
            conversation=messages,
            add_generation_prompt=True,
            tokenize=False,
        )
        return self.tokenizer.encode(prompt)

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

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
    ) -> Dict[str, Any]:
        with self._infer_lock:
            input_ids = self._build_inputs(messages)
            out_ids = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
            )
        completion_ids = [int(t) for t in out_ids[len(input_ids):]]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)
        return {
            "text": completion_text,
            "prompt_tokens": len(input_ids),
            "completion_tokens": len(completion_ids),
            "finish_reason": self._finish_reason(completion_ids, max_new_tokens),
        }

    def stream_generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: int,
        top_k: int,
        top_p: float,
        temperature: float,
    ) -> Iterable[Dict[str, Any]]:
        with self._infer_lock:
            input_ids = self._build_inputs(messages)
            generated_ids: List[int] = []
            prefix_ids: List[int] = []
            pending_ids: List[int] = []
            prefix_text = ""

            for token_id in self.model.generate_stream(
                input_ids,
                max_new_tokens=max_new_tokens,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
            ):
                tid = int(token_id)
                generated_ids.append(tid)
                pending_ids.append(tid)

                window_text = self.tokenizer.decode(prefix_ids + pending_ids, skip_special_tokens=True)
                if window_text.endswith("\ufffd"):
                    continue

                if window_text.startswith(prefix_text):
                    delta = window_text[len(prefix_text):]
                else:
                    # Fallback for rare decode normalization mismatch.
                    delta = self.tokenizer.decode(pending_ids, skip_special_tokens=True)

                prefix_ids = (prefix_ids + pending_ids)[-4:]
                pending_ids.clear()
                prefix_text = self.tokenizer.decode(prefix_ids, skip_special_tokens=True)

                if delta:
                    yield {
                        "delta": delta,
                        "prompt_tokens": len(input_ids),
                        "completion_tokens": len(generated_ids),
                    }

            if pending_ids:
                window_text = self.tokenizer.decode(prefix_ids + pending_ids, skip_special_tokens=True)
                if window_text.startswith(prefix_text):
                    delta = window_text[len(prefix_text):]
                else:
                    delta = self.tokenizer.decode(pending_ids, skip_special_tokens=True)
                if delta:
                    yield {
                        "delta": delta,
                        "prompt_tokens": len(input_ids),
                        "completion_tokens": len(generated_ids),
                    }

            yield {
                "delta": "",
                "prompt_tokens": len(input_ids),
                "completion_tokens": len(generated_ids),
                "finish_reason": self._finish_reason(generated_ids, max_new_tokens),
            }


def create_app(engine: ChatEngine, served_model_name: str) -> FastAPI:
    app = FastAPI(title="wGInfer Chat Server", version="0.1.0")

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

    @app.post("/v1/chat/completions")
    def chat_completions(payload: ChatCompletionRequest) -> Any:
        messages = normalize_messages(payload.messages)
        max_new_tokens = payload.max_tokens if payload.max_tokens is not None else (
            payload.max_new_tokens if payload.max_new_tokens is not None else 128
        )
        model_name = payload.model if payload.model is not None else served_model_name

        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not payload.stream:
            result = engine.generate(
                messages=messages,
                max_new_tokens=max_new_tokens,
                top_k=payload.top_k,
                top_p=payload.top_p,
                temperature=payload.temperature,
            )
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

        def stream_iter():
            first_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
            }
            yield f"data: {json.dumps(first_chunk, ensure_ascii=False)}\n\n"

            final_info = None
            for item in engine.stream_generate(
                messages=messages,
                max_new_tokens=max_new_tokens,
                top_k=payload.top_k,
                top_p=payload.top_p,
                temperature=payload.temperature,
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
    return parser.parse_args()


def main():
    args = parse_args()
    served_model_name = args.served_model_name or f"wginfer-{args.model_type}"
    engine = ChatEngine(model_path=args.model, device=args.device, model_type=args.model_type)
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
