"""Async multi-user concurrency tests for app/chat_server.py with ContinuousBatchingEngine."""

import asyncio
import importlib.util
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from wginfer.core import DeviceType
from wginfer.engine import ContinuousBatchingEngine, EngineConfig
from wginfer.models import create_model

spec = importlib.util.spec_from_file_location("wginfer_chat_server_conc", str(REPO_ROOT / "app" / "chat_server.py"))
chat_server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(chat_server)


class _DummyTokenizer:
    def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=False, **kwargs):
        return "|".join(m["content"] for m in conversation)

    def encode(self, text):
        # Deterministic byte-like token IDs in [1, 90].
        return [1 + (ord(ch) % 89) for ch in text] or [1]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"<{int(i)}>" for i in ids)


def _build_engine(directory, device):
    config = Qwen2Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
        eos_token_id=96,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(31)
        ref = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    ref.save_pretrained(directory)

    model = create_model("qwen2", directory, device, kv_page_size=4, kv_pool_pages=64)
    engine = chat_server.ChatEngine.__new__(chat_server.ChatEngine)
    engine.model_path = directory
    engine.device_name = "nvidia" if device == DeviceType.NVIDIA else "cpu"
    engine.model_type = "qwen2"
    engine.max_image_pixels = 0
    engine.tokenizer = _DummyTokenizer()
    engine.model = model
    engine.processor = None
    engine._infer_lock = threading.Lock()
    engine._scheduler = ContinuousBatchingEngine(
        model,
        EngineConfig(
            max_batch_size=8,
            max_num_batched_tokens=64,
            chunked_prefill_size=8,
            enable_chunked_prefill=True,
            kv_headroom_pages=1,
        ),
    )
    engine._scheduler.start()
    return engine


async def _asgi_request(app, method: str, path: str, body: dict | None = None, *, on_chunk=None):
    payload = json.dumps(body).encode("utf-8") if body is not None else b""
    sent_body = False

    async def receive():
        nonlocal sent_body
        if not sent_body:
            sent_body = True
            return {"type": "http.request", "body": payload, "more_body": False}
        # Block until cancelled on disconnect simulation.
        await asyncio.Event().wait()

    status_code = None
    chunks: list[bytes] = []

    async def send(message):
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = message["status"]
        elif message["type"] == "http.response.body":
            chunk = message.get("body", b"")
            if chunk:
                chunks.append(chunk)
                if on_chunk is not None:
                    on_chunk(chunk)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await app(scope, receive, send)
    return status_code, b"".join(chunks).decode("utf-8")


def _parse_sse_text(raw: str) -> tuple[str, str | None]:
    parts = []
    finish_reason = None
    for line in raw.splitlines():
        if not line.startswith("data: "):
            continue
        data = line[len("data: ") :]
        if data == "[DONE]":
            break
        obj = json.loads(data)
        choices = obj.get("choices") or []
        if choices:
            delta = choices[0].get("delta") or {}
            if "content" in delta:
                parts.append(delta["content"])
            if choices[0].get("finish_reason") is not None:
                finish_reason = choices[0]["finish_reason"]
    return "".join(parts), finish_reason


class ChatServerConcurrencyTests(unittest.TestCase):
    def _run_concurrent_suite(self, device):
        with tempfile.TemporaryDirectory() as directory:
            engine = _build_engine(directory, device)
            app = chat_server.create_app(engine, served_model_name="wginfer-qwen2-test")
            prompts = [f"hello-{i}-{'x' * i}" for i in range(4)]
            max_new = 10

            # Compute serial greedy reference texts directly from model.generate.
            expected = {}
            for p in prompts:
                ids = engine.tokenizer.encode(p)
                out = engine.model.generate(ids, max_new_tokens=max_new, top_k=1, top_p=1.0, temperature=1.0)
                expected[p] = engine.tokenizer.decode(out[len(ids) :], skip_special_tokens=True)

            async def run_all():
                # 1. Verify /v1/engine/stats initial state.
                code, raw_stats = await _asgi_request(app, "GET", "/v1/engine/stats")
                self.assertEqual(code, 200)
                stats0 = json.loads(raw_stats)
                self.assertTrue(stats0["continuous_batching"])

                # 2. Launch 4 streaming + 4 non-streaming requests concurrently.
                event_log: list[tuple[str, str]] = []

                async def do_stream(idx, p):
                    def on_chunk(chunk: bytes):
                        txt = chunk.decode("utf-8", errors="ignore")
                        if '"content"' in txt:
                            event_log.append((f"s{idx}", "delta"))
                        if "[DONE]" in txt:
                            event_log.append((f"s{idx}", "done"))

                    code, raw = await _asgi_request(
                        app,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": p}],
                            "stream": True,
                            "max_tokens": max_new,
                            "temperature": 0.0,
                        },
                        on_chunk=on_chunk,
                    )
                    self.assertEqual(code, 200)
                    text, fr = _parse_sse_text(raw)
                    self.assertEqual(text, expected[p], f"stream mismatch for {p}")
                    self.assertIn(fr, ("stop", "length"))

                async def do_nonstream(p):
                    code, raw = await _asgi_request(
                        app,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": p}],
                            "stream": False,
                            "max_tokens": max_new,
                            "temperature": 0.0,
                        },
                    )
                    self.assertEqual(code, 200)
                    obj = json.loads(raw)
                    self.assertEqual(obj["choices"][0]["message"]["content"], expected[p])

                await asyncio.gather(
                    *(do_stream(i, p) for i, p in enumerate(prompts)),
                    *(do_nonstream(p) for p in prompts),
                )

                # Confirm multiple streams delivered deltas before the first stream completed.
                seen_before_first_done = set()
                for rid, kind in event_log:
                    if kind == "done":
                        break
                    if kind == "delta":
                        seen_before_first_done.add(rid)
                self.assertGreaterEqual(
                    len(seen_before_first_done), 2, f"Streams did not interleave: {event_log}"
                )

                # 3. Simulate client disconnect mid-stream and verify KV pool reclamation.
                disconnect_event = asyncio.Event()
                deltas_seen = 0

                class _AbortStream(Exception):
                    pass

                def on_abort_chunk(chunk: bytes):
                    nonlocal deltas_seen
                    if b'"content"' in chunk:
                        deltas_seen += 1
                        if deltas_seen >= 2:
                            disconnect_event.set()
                            raise _AbortStream()

                with self.assertRaises(_AbortStream):
                    await _asgi_request(
                        app,
                        "POST",
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": "long-disconnect-test"}],
                            "stream": True,
                            "max_tokens": 60,
                            "temperature": 0.0,
                        },
                        on_chunk=on_abort_chunk,
                    )
                self.assertTrue(disconnect_event.is_set())

                # Give scheduler thread a moment to reclaim the cancelled request.
                for _ in range(50):
                    _, raw_stats = await _asgi_request(app, "GET", "/v1/engine/stats")
                    st = json.loads(raw_stats)
                    if st["running"] == 0 and st["kv_pool"]["free_pages"] == st["kv_pool"]["total_pages"]:
                        break
                    await asyncio.sleep(0.01)
                self.assertEqual(st["running"], 0)
                self.assertEqual(st["kv_pool"]["free_pages"], st["kv_pool"]["total_pages"])
                self.assertGreater(st["total_steps"], 0)

            try:
                asyncio.run(run_all())
            finally:
                engine.close()

    def test_cpu_concurrency(self):
        self._run_concurrent_suite(DeviceType.CPU)

    def test_nvidia_concurrency(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._run_concurrent_suite(DeviceType.NVIDIA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
