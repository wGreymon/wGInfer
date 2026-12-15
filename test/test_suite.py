import base64
import gc
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from wginfer._wginfer.models import (
    Qwen3_5LayerType,
    Qwen3_5Meta,
    Qwen3_5Model,
    Qwen3_5VisionMeta,
    Qwen3_5VisionModel,
)
from wginfer.core import DataType, DeviceType, Ops, RuntimeAPI, Tensor
from wginfer.models.qwen3_5 import (
    compute_qwen3_5_rope_index,
    load_qwen3_5_weight_index,
    parse_qwen3_5_text_meta,
    parse_qwen3_5_vision_meta,
)

if __package__:
    from . import test_benchmark_infer
    from . import test_model_config
else:
    import test_benchmark_infer
    import test_model_config

REPO_ROOT = Path(__file__).resolve().parents[1]

try:
    import fastapi  # noqa: F401
    import httpx  # noqa: F401
    from fastapi.testclient import TestClient

    HAS_CHAT_SERVER_DEPS = True
except Exception:
    HAS_CHAT_SERVER_DEPS = False


class TestModelConfig(unittest.TestCase):
    def test_qwen2_compatible_config(self):
        test_model_config.test_qwen2_compatible_config()

    def test_qwen2_explicit_dense_layers(self):
        test_model_config.test_qwen2_explicit_dense_layers()

    def test_nested_text_config_and_rope_parameters(self):
        test_model_config.test_nested_text_config_and_rope_parameters()

    def test_qwen3_5_derives_layer_types_from_interval(self):
        test_model_config.test_qwen3_5_derives_layer_types_from_interval()

    def test_qwen3_5_rejects_bad_layer_types_length(self):
        test_model_config.test_qwen3_5_rejects_bad_layer_types_length()

    def test_reject_qwen3_5_for_qwen2_loader(self):
        test_model_config.test_reject_qwen3_5_for_qwen2_loader()

    def test_real_qwen3_5_config_file(self):
        test_model_config.test_real_qwen3_5_config_file()

    def test_registry_supports_explicit_model_types(self):
        test_model_config.test_registry_supports_explicit_model_types()

    def test_create_model_builds_qwen3_5_skeleton(self):
        test_model_config.test_create_model_builds_qwen3_5_skeleton()

    def test_qwen3_5_single_shard_index_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            save_file(
                {
                    "model.language_model.embed_tokens.weight": torch.zeros(4, 4, dtype=torch.bfloat16),
                    "model.language_model.norm.weight": torch.zeros(4, dtype=torch.bfloat16),
                    "model.language_model.layers.0.input_layernorm.weight": torch.zeros(4, dtype=torch.bfloat16),
                },
                str(root / "model.safetensors"),
            )
            idx = load_qwen3_5_weight_index(root)
            self.assertEqual(idx.shard_files, ("model.safetensors",))
            self.assertEqual(idx.language_model_global_weight_count, 2)
            self.assertEqual(idx.language_model_weight_count, 1)
            self.assertGreater(idx.total_size, 0)


class TestBenchmarkInfer(unittest.TestCase):
    def test_random_workload(self):
        test_benchmark_infer.test_random_workload()

    def test_streamer_ignores_prompt(self):
        test_benchmark_infer.test_streamer_ignores_prompt()

    def test_metrics(self):
        test_benchmark_infer.test_metrics()

    def test_serving_report(self):
        test_benchmark_infer.test_serving_report()


class TestPythonBridge(unittest.TestCase):
    def test_lazy_models_import(self):
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "python")}
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys, wginfer; "
                    "assert 'torch' not in sys.modules; "
                    "_ = wginfer.core.Tensor([2], wginfer.core.DataType.F32); "
                    "assert 'torch' not in sys.modules"
                ),
            ],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def _check_dlpack_device(self, wg_dev: DeviceType, pt_dev: str):
        for pt_dt, wg_dt in (
            (torch.float32, DataType.F32),
            (torch.float16, DataType.F16),
            (torch.bfloat16, DataType.BF16),
            (torch.int64, DataType.I64),
        ):
            if pt_dt == torch.int64:
                pt_src = torch.arange(24, dtype=pt_dt, device=pt_dev).reshape(4, 6)
            else:
                pt_src = torch.randn(4, 6, dtype=pt_dt, device=pt_dev)

            wg_t = Tensor.from_dlpack(pt_src)
            self.assertEqual(wg_t.data_ptr(), pt_src.data_ptr())
            self.assertEqual(wg_t.shape(), (4, 6))
            self.assertEqual(wg_t.dtype(), wg_dt)
            self.assertEqual(wg_t.device_type(), wg_dev)

            pt_roundtrip = torch.from_dlpack(wg_t)
            self.assertEqual(pt_roundtrip.data_ptr(), pt_src.data_ptr())
            self.assertTrue(torch.equal(pt_roundtrip, pt_src))

            pt_view = pt_src[:, ::2]
            wg_view = Tensor.from_dlpack(pt_view)
            self.assertEqual(wg_view.data_ptr(), pt_view.data_ptr())
            self.assertEqual(wg_view.shape(), (4, 3))
            self.assertFalse(wg_view.is_contiguous())
            wg_contig = wg_view.contiguous()
            pt_contig = torch.from_dlpack(wg_contig)
            self.assertTrue(torch.equal(pt_contig, pt_view.contiguous()))

            cap = wg_t.__dlpack__()
            del cap
            gc.collect()

            with self.assertRaises(BufferError):
                wg_t.__dlpack__(copy=True)
            wrong_dev = (2, 0) if wg_dev == DeviceType.CPU else (1, 0)
            with self.assertRaises(BufferError):
                wg_t.__dlpack__(dl_device=wrong_dev)

    def test_dlpack_cpu_roundtrip(self):
        self._check_dlpack_device(DeviceType.CPU, "cpu")

    def test_dlpack_cuda_roundtrip(self):
        if RuntimeAPI(DeviceType.NVIDIA).get_device_count() == 0 or not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        self._check_dlpack_device(DeviceType.NVIDIA, "cuda")

        stream = torch.cuda.Stream()
        pt_a = torch.ones(1024, dtype=torch.float32, device="cuda") * 3.0
        pt_b = torch.ones(1024, dtype=torch.float32, device="cuda") * 4.0
        wg_a = Tensor.from_dlpack(pt_a)
        wg_b = Tensor.from_dlpack(pt_b)
        wg_c = Tensor([1024], DataType.F32, DeviceType.NVIDIA)
        Ops.add(wg_c, wg_a, wg_b)
        with torch.cuda.stream(stream):
            pt_c = torch.from_dlpack(wg_c)
            self.assertTrue(torch.allclose(pt_c, torch.full_like(pt_c, 7.0)))
        torch.cuda.synchronize()


@unittest.skipUnless(HAS_CHAT_SERVER_DEPS, "fastapi/httpx not installed")
class TestChatServer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("wginfer_chat_server", str(REPO_ROOT / "app" / "chat_server.py"))
        cls.chat_server = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.chat_server)

    def _make_fake_tokenizer(self):
        token_map = {10: None, 11: "你", 12: "好", 99: ""}

        class FakeTokenizer:
            def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=False, **kwargs):
                return "|".join(f"{m['role']}:{m['content']}" for m in conversation)

            def encode(self, text):
                return [1, 2, 3]

            def decode(self, ids, skip_special_tokens=True):
                out = []
                i = 0
                while i < len(ids):
                    tid = int(ids[i])
                    if tid == 10:
                        if i + 1 < len(ids) and int(ids[i + 1]) == 11:
                            out.append("你")
                            i += 2
                            continue
                        out.append("\ufffd")
                    elif tid == 99 and skip_special_tokens:
                        pass
                    else:
                        out.append(token_map.get(tid, f"<{tid}>"))
                    i += 1
                return "".join(out)

        return FakeTokenizer()

    def _build_client(
        self,
        token_sequence,
        *,
        multimodal: bool = False,
        recorded: list | None = None,
        max_image_pixels: int = 0,
        sampling_calls: list | None = None,
    ):
        chat_server = self.chat_server

        class FakeModel:
            def __init__(self):
                self.meta = SimpleNamespace(end_token=99)

            def generate_stream(self, inputs, max_new_tokens=128, top_k=1, top_p=1.0, temperature=1.0):
                if sampling_calls is not None:
                    sampling_calls.append((top_k, top_p, temperature))
                for tok in token_sequence[:max_new_tokens]:
                    yield tok
                    if tok == self.meta.end_token:
                        break

            def generate(self, inputs, max_new_tokens=128, top_k=1, top_p=1.0, temperature=1.0):
                return list(inputs) + list(
                    self.generate_stream(inputs, max_new_tokens=max_new_tokens, top_k=top_k, top_p=top_p, temperature=temperature)
                )

        engine = chat_server.ChatEngine.__new__(chat_server.ChatEngine)
        engine.model_path = "/tmp/fake-model"
        engine.device_name = "cpu"
        engine.model_type = "qwen3_5" if multimodal else "qwen2"
        engine.tokenizer = self._make_fake_tokenizer()
        engine._infer_lock = threading.Lock()
        engine.processor = None
        engine.max_image_pixels = max_image_pixels

        if multimodal:
            class FakeProcessor:
                def apply_chat_template(
                    self,
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    **kwargs,
                ):
                    obs = []
                    has_img = False
                    has_vid = False
                    for msg in messages:
                        for part in msg.get("content", []):
                            if isinstance(part, dict) and part.get("type") == "image":
                                has_img = True
                                obs.append(("image", part["image"].size))
                            elif isinstance(part, dict) and part.get("type") == "video":
                                has_vid = True
                                vid = part["video"]
                                obs.append(("video", tuple(vid.shape), str(vid.dtype)))
                    if recorded is not None:
                        recorded.append(obs)
                    out = {
                        "input_ids": torch.tensor([[1, 2, 3, 4]], dtype=torch.int64),
                        "mm_token_type_ids": torch.tensor([[0, 1, 0, 0]], dtype=torch.int64),
                    }
                    if has_img:
                        out["pixel_values"] = torch.zeros((4, 1536), dtype=torch.float32)
                        out["image_grid_thw"] = torch.tensor([[1, 4, 4]], dtype=torch.int64)
                    if has_vid:
                        out["pixel_values_videos"] = torch.zeros((4, 1536), dtype=torch.float32)
                        out["video_grid_thw"] = torch.tensor([[2, 2, 4]], dtype=torch.int64)
                    return out

            class FakeMultimodalModel(FakeModel):
                def __init__(self):
                    super().__init__()
                    self.text_only = False

                def generate_multimodal_stream(
                    self,
                    input_ids,
                    pixel_values=None,
                    image_grid_thw=None,
                    pixel_values_videos=None,
                    video_grid_thw=None,
                    mm_token_type_ids=None,
                    max_new_tokens=128,
                    top_k=1,
                    top_p=1.0,
                    temperature=1.0,
                ):
                    if sampling_calls is not None:
                        sampling_calls.append((top_k, top_p, temperature))
                    for tok in token_sequence[:max_new_tokens]:
                        yield tok
                        if tok == self.meta.end_token:
                            break

                def generate_multimodal(self, input_ids, **kwargs):
                    prompt = [int(x) for x in input_ids[0].tolist()]
                    return prompt + list(self.generate_multimodal_stream(input_ids, **kwargs))

            engine.processor = FakeProcessor()
            engine.model = FakeMultimodalModel()
        else:
            engine.model = FakeModel()

        app = chat_server.create_app(engine, served_model_name="wginfer-test")
        return TestClient(app)

    @staticmethod
    def _png_data_uri(width: int = 16, height: int = 16, color=(200, 40, 40)) -> str:
        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (width, height), color).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/png;base64,{b64}"

    def test_health_and_validation(self):
        client = self._build_client([12, 99])
        resp = client.get("/health")
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json(), {"status": "ok"})

        for bad_payload in (
            {"messages": []},
            {"messages": [{"role": "tool", "content": "x"}]},
            {"messages": [{"role": "user", "content": "hi"}], "temperature": -0.5},
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0},
        ):
            r = client.post("/v1/chat/completions", json=bad_payload)
            self.assertEqual(r.status_code, 422, msg=f"payload={bad_payload}, body={r.text}")

    def test_finish_reason_stop_and_length_non_streaming(self):
        client = self._build_client([10, 11, 12, 99])
        stop_resp = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": False},
        )
        self.assertEqual(stop_resp.status_code, 200)
        body = stop_resp.json()
        self.assertEqual(body["choices"][0]["message"]["content"], "你好")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")

        client_long = self._build_client([12, 12, 12, 12])
        len_resp = client_long.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": False},
        )
        self.assertEqual(len_resp.status_code, 200)
        self.assertEqual(len_resp.json()["choices"][0]["finish_reason"], "length")

    def test_streaming_incremental_utf8_and_finish_reason(self):
        client = self._build_client([10, 11, 12, 99])
        with client.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 8, "stream": True},
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            lines = [line for line in resp.iter_lines() if line]

        self.assertEqual(lines[-1], "data: [DONE]")
        events = [json.loads(line[6:]) for line in lines[:-1] if line.startswith("data: ")]
        deltas = [
            ev["choices"][0]["delta"].get("content", "")
            for ev in events
            if ev.get("choices") and "content" in ev["choices"][0]["delta"]
        ]
        for d in deltas:
            self.assertNotIn("\ufffd", d)
        self.assertEqual("".join(deltas), "你好")
        finish_reasons = [
            ev["choices"][0]["finish_reason"]
            for ev in events
            if ev.get("choices") and ev["choices"][0]["finish_reason"] is not None
        ]
        self.assertEqual(finish_reasons, ["stop"])

        client_long = self._build_client([12, 12, 12, 12])
        with client_long.stream(
            "POST",
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "hi"}], "max_tokens": 2, "stream": True},
        ) as resp:
            self.assertEqual(resp.status_code, 200)
            lines_len = [line for line in resp.iter_lines() if line]
        events_len = [json.loads(line[6:]) for line in lines_len[:-1] if line.startswith("data: ")]
        finish_len = [
            ev["choices"][0]["finish_reason"]
            for ev in events_len
            if ev.get("choices") and ev["choices"][0]["finish_reason"] is not None
        ]
        self.assertEqual(finish_len, ["length"])

    def test_models_endpoint_and_text_only_rejects_multimodal(self):
        client = self._build_client([12, 99])
        models_resp = client.get("/v1/models")
        self.assertEqual(models_resp.status_code, 200)
        models_body = models_resp.json()
        self.assertEqual(models_body["object"], "list")
        self.assertEqual(models_body["data"][0]["id"], "wginfer-test")

        uri = self._png_data_uri(16, 16)
        for stream_flag in (False, True):
            resp = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": uri}},
                                {"type": "text", "text": "describe"},
                            ],
                        }
                    ],
                    "stream": stream_flag,
                },
            )
            self.assertEqual(resp.status_code, 400, msg=f"stream={stream_flag}: {resp.text}")

    def test_multimodal_image_and_video_completions(self):
        recorded = []
        client = self._build_client([10, 11, 12, 99], multimodal=True, recorded=recorded)
        uri = self._png_data_uri(16, 16)

        # 1. Non-streaming OpenAI image_url completion
        img_payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": uri}},
                        {"type": "text", "text": "what color?"},
                    ],
                }
            ],
            "max_tokens": 8,
            "stream": False,
        }
        resp = client.post("/v1/chat/completions", json=img_payload)
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        body = resp.json()
        self.assertEqual(recorded[-1], [("image", (16, 16))])
        self.assertEqual(body["choices"][0]["message"]["content"], "你好")
        self.assertEqual(body["choices"][0]["finish_reason"], "stop")
        self.assertEqual(body["usage"], {"prompt_tokens": 4, "completion_tokens": 4, "total_tokens": 8})

        # 2. Streaming OpenAI image_url completion
        img_payload["stream"] = True
        with client.stream("POST", "/v1/chat/completions", json=img_payload) as sresp:
            self.assertEqual(sresp.status_code, 200)
            lines = [line for line in sresp.iter_lines() if line]
        self.assertEqual(lines[-1], "data: [DONE]")
        events = [json.loads(line[6:]) for line in lines[:-1] if line.startswith("data: ")]
        deltas = [
            ev["choices"][0]["delta"].get("content", "")
            for ev in events
            if ev.get("choices") and "content" in ev["choices"][0]["delta"]
        ]
        self.assertEqual("".join(deltas), "你好")
        finish_reasons = [
            ev["choices"][0]["finish_reason"]
            for ev in events
            if ev.get("choices") and ev["choices"][0]["finish_reason"] is not None
        ]
        self.assertEqual(finish_reasons, ["stop"])

        # 3. Non-streaming 2-frame video completion
        vid_payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "video", "video": [uri, uri]},
                        {"type": "text", "text": "describe motion"},
                    ],
                }
            ],
            "max_tokens": 8,
            "stream": False,
        }
        vresp = client.post("/v1/chat/completions", json=vid_payload)
        self.assertEqual(vresp.status_code, 200, msg=vresp.text)
        self.assertEqual(recorded[-1], [("video", (2, 16, 16, 3), "uint8")])
        self.assertEqual(vresp.json()["choices"][0]["message"]["content"], "你好")

    def test_greedy_temperature_zero_and_max_image_pixels(self):
        recorded = []
        sampling_calls = []
        client = self._build_client(
            [12, 99],
            multimodal=True,
            recorded=recorded,
            max_image_pixels=256,
            sampling_calls=sampling_calls,
        )
        uri = self._png_data_uri(32, 32)
        resp = client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": uri}},
                            {"type": "text", "text": "describe"},
                        ],
                    }
                ],
                "temperature": 0.0,
                "top_k": 5,
                "top_p": 0.9,
                "max_tokens": 4,
            },
        )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        self.assertEqual(sampling_calls, [(1, 1.0, 1.0)])
        self.assertEqual(len(recorded), 1)
        self.assertEqual(recorded[0][0][0], "image")
        w, h = recorded[0][0][1]
        self.assertLessEqual(w * h, 256)


def _pt_rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    inv_rms = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * w.float()).to(x.dtype)


def _pt_apply_mrope(
    x: torch.Tensor,
    pos_3d: torch.Tensor,
    rotary_dim: int,
    theta: float,
    mrope_section: tuple[int, int, int],
    interleaved: bool,
) -> torch.Tensor:
    half = rotary_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=x.device) / rotary_dim))
    freqs = pos_3d.to(device=x.device, dtype=torch.float32)[..., None] * inv_freq[None, None, :]
    if interleaved:
        combined = freqs[0].clone()
        _, sec_h, sec_w = mrope_section
        for dim_idx, offset, sec in ((1, 1, sec_h), (2, 2, sec_w)):
            length = sec * 3
            idx = slice(offset, length, 3)
            combined[:, idx] = freqs[dim_idx, :, idx]
    else:
        sec_t, sec_h, _ = mrope_section
        combined = torch.cat(
            [
                freqs[0, :, :sec_t],
                freqs[1, :, sec_t : sec_t + sec_h],
                freqs[2, :, sec_t + sec_h :],
            ],
            dim=-1,
        )
    cos = combined.cos()[:, None, :]
    sin = combined.sin()[:, None, :]
    xf = x.to(torch.float32)
    x_rot = xf[..., :rotary_dim]
    x_pass = xf[..., rotary_dim:]
    a = x_rot[..., :half]
    b = x_rot[..., half:]
    out_rot = torch.cat([a * cos - b * sin, b * cos + a * sin], dim=-1)
    return torch.cat([out_rot, x_pass], dim=-1).to(x.dtype)


class _TinyHybridQwen3_5Ref:
    def __init__(self, weights: dict[str, torch.Tensor], cfg: dict):
        self.w = weights
        self.cfg = cfg
        self.conv_state = torch.zeros(
            cfg["linear_conv_kernel_dim"] - 1,
            2 * cfg["lk_heads"] * cfg["lk_dim"] + cfg["lv_heads"] * cfg["lv_dim"],
            dtype=weights["in_embed"].dtype,
            device=weights["in_embed"].device,
        )
        self.rec_state = torch.zeros(
            cfg["lv_heads"], cfg["lk_dim"], cfg["lv_dim"],
            dtype=torch.float32,
            device=weights["in_embed"].device,
        )
        self.k_cache = None
        self.v_cache = None

    def reset(self):
        self.conv_state.zero_()
        self.rec_state.zero_()
        self.k_cache = None
        self.v_cache = None

    def step(self, inputs_embeds: torch.Tensor, pos_3d: torch.Tensor) -> torch.Tensor:
        cfg = self.cfg
        w = self.w
        eps = cfg["eps"]
        seqlen = inputs_embeds.shape[0]
        x = inputs_embeds

        # Layer 0: linear attention
        x_norm = _pt_rms_norm(x, w["0.attn_norm_w"], eps)
        qkv = x_norm @ w["0.qkv_w"].T
        z = (x_norm @ w["0.z_w"].T).view(seqlen, cfg["lv_heads"], cfg["lv_dim"])
        a = x_norm @ w["0.a_w"].T
        b = x_norm @ w["0.b_w"].T

        conv_buf = torch.cat([self.conv_state, qkv], dim=0)
        self.conv_state = conv_buf[-(cfg["linear_conv_kernel_dim"] - 1) :].clone()
        mixed = F.conv1d(
            conv_buf.T.unsqueeze(0).float(),
            w["0.conv_w"].float(),
            groups=conv_buf.shape[1],
        )[0].T
        mixed = F.silu(mixed).to(x.dtype)

        k_dim_tot = cfg["lk_heads"] * cfg["lk_dim"]
        v_dim_tot = cfg["lv_heads"] * cfg["lv_dim"]
        q, k, v = torch.split(mixed, [k_dim_tot, k_dim_tot, v_dim_tot], dim=-1)
        q = q.view(seqlen, cfg["lk_heads"], cfg["lk_dim"]).float()
        k = k.view(seqlen, cfg["lk_heads"], cfg["lk_dim"]).float()
        v = v.view(seqlen, cfg["lv_heads"], cfg["lv_dim"]).float()
        q = q * torch.rsqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) * (cfg["lk_dim"] ** -0.5)
        k = k * torch.rsqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        rep = cfg["lv_heads"] // cfg["lk_heads"]
        q = q.repeat_interleave(rep, dim=1)
        k = k.repeat_interleave(rep, dim=1)
        g = -w["0.a_log"].float().exp() * F.softplus(a.float() + w["0.dt_bias"].float())
        beta = torch.sigmoid(b.float())

        lin_outs = []
        for t in range(seqlen):
            self.rec_state = self.rec_state * g[t].exp()[:, None, None]
            kv_mem = (self.rec_state * k[t, :, :, None]).sum(dim=1)
            delta = (v[t] - kv_mem) * beta[t, :, None]
            self.rec_state = self.rec_state + k[t, :, :, None] * delta[:, None, :]
            lin_outs.append((self.rec_state * q[t, :, :, None]).sum(dim=1))
        lin_out = torch.stack(lin_outs, dim=0).to(x.dtype)
        gated_lin = _pt_rms_norm(lin_out, w["0.norm_w"], eps) * F.silu(z.float()).to(x.dtype)
        attn_proj = gated_lin.reshape(seqlen, v_dim_tot) @ w["0.o_w"].T

        x = x + attn_proj
        x_norm = _pt_rms_norm(x, w["0.mlp_norm_w"], eps)
        mlp_h = F.silu((x_norm @ w["0.gate_w"].T).float()).to(x.dtype) * (x_norm @ w["0.up_w"].T)
        x = x + mlp_h @ w["0.down_w"].T

        # Layer 1: full attention
        x_norm = _pt_rms_norm(x, w["1.attn_norm_w"], eps)
        q_gate = (x_norm @ w["1.q_w"].T).view(seqlen, cfg["nh"], 2 * cfg["dh"])
        q_raw, gate = q_gate[..., : cfg["dh"]], q_gate[..., cfg["dh"] :].reshape(seqlen, cfg["nh"] * cfg["dh"])
        q1 = _pt_rms_norm(q_raw, w["1.q_norm_w"], eps)
        k1 = _pt_rms_norm((x_norm @ w["1.k_w"].T).view(seqlen, cfg["nkvh"], cfg["dh"]), w["1.k_norm_w"], eps)
        v1 = (x_norm @ w["1.v_w"].T).view(seqlen, cfg["nkvh"], cfg["dh"])

        rotary_dim = int(cfg["dh"] * cfg["partial_rotary_factor"]) & ~1
        q1 = _pt_apply_mrope(q1, pos_3d, rotary_dim, cfg["theta"], cfg["mrope_section"], cfg["mrope_interleaved"])
        k1 = _pt_apply_mrope(k1, pos_3d, rotary_dim, cfg["theta"], cfg["mrope_section"], cfg["mrope_interleaved"])

        past_len = 0 if self.k_cache is None else self.k_cache.shape[0]
        self.k_cache = k1 if self.k_cache is None else torch.cat([self.k_cache, k1], dim=0)
        self.v_cache = v1 if self.v_cache is None else torch.cat([self.v_cache, v1], dim=0)
        total_len = self.k_cache.shape[0]

        gqa = cfg["nh"] // cfg["nkvh"]
        k_exp = self.k_cache.repeat_interleave(gqa, dim=1)
        v_exp = self.v_cache.repeat_interleave(gqa, dim=1)
        scores = torch.einsum("qhd,khd->hqk", q1.float(), k_exp.float()) * (cfg["dh"] ** -0.5)
        q_pos = torch.arange(past_len, past_len + seqlen, device=x.device)[:, None]
        k_pos = torch.arange(total_len, device=x.device)[None, :]
        scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = F.softmax(scores, dim=-1).to(x.dtype)
        attn_out = torch.einsum("hqk,khd->qhd", probs.float(), v_exp.float()).to(x.dtype)
        gated_full = attn_out.reshape(seqlen, cfg["nh"] * cfg["dh"]) * torch.sigmoid(gate.float()).to(x.dtype)
        full_proj = gated_full @ w["1.o_w"].T

        x = x + full_proj
        x_norm = _pt_rms_norm(x, w["1.mlp_norm_w"], eps)
        mlp_h = F.silu((x_norm @ w["1.gate_w"].T).float()).to(x.dtype) * (x_norm @ w["1.up_w"].T)
        x = x + mlp_h @ w["1.down_w"].T

        x_final = _pt_rms_norm(x, w["out_norm_w"], eps)
        return x_final @ w["in_embed"].T


class TestQwen3_5MultimodalLLM(unittest.TestCase):
    @staticmethod
    def _to_wg(tensor: torch.Tensor, device: DeviceType, dtype: DataType | None = None) -> Tensor:
        dt_map = {DataType.F32: torch.float32, DataType.BF16: torch.bfloat16, DataType.F16: torch.float16}
        if dtype is not None:
            tensor = tensor.to(dt_map[dtype])
        else:
            dtype = {torch.float32: DataType.F32, torch.bfloat16: DataType.BF16, torch.float16: DataType.F16}[tensor.dtype]
        pt_host = tensor.detach().cpu().contiguous()
        t = Tensor(list(pt_host.shape), dtype, device)
        t.load(pt_host.data_ptr())
        return t

    def _build_synthetic_pair(self, device: DeviceType, dtype: DataType):
        pt_dtype = torch.float32 if dtype == DataType.F32 else torch.bfloat16
        pt_dev = "cuda" if device == DeviceType.NVIDIA else "cpu"
        gen = torch.Generator(device="cpu").manual_seed(42)

        def rand(*shape, dt=pt_dtype, scale=0.05):
            return (torch.randn(*shape, generator=gen, dtype=torch.float32) * scale).to(device=pt_dev, dtype=dt)

        def ones(*shape, dt=pt_dtype):
            return torch.ones(*shape, device=pt_dev, dtype=dt)

        cfg = {
            "hs": 64,
            "nh": 4,
            "nkvh": 2,
            "dh": 32,
            "di": 128,
            "voc": 64,
            "maxseq": 64,
            "eps": 1e-6,
            "theta": 10000.0,
            "partial_rotary_factor": 0.5,
            "lk_heads": 2,
            "lv_heads": 4,
            "lk_dim": 16,
            "lv_dim": 16,
            "linear_conv_kernel_dim": 4,
            "mrope_interleaved": True,
            "mrope_section": (3, 3, 2),
        }
        qkv_dim = 2 * cfg["lk_heads"] * cfg["lk_dim"] + cfg["lv_heads"] * cfg["lv_dim"]
        val_dim = cfg["lv_heads"] * cfg["lv_dim"]
        w = {
            "in_embed": rand(cfg["voc"], cfg["hs"], scale=0.2),
            "out_norm_w": ones(cfg["hs"]) + rand(cfg["hs"], scale=0.1),
            "0.attn_norm_w": ones(cfg["hs"]) + rand(cfg["hs"], scale=0.1),
            "0.mlp_norm_w": ones(cfg["hs"]) + rand(cfg["hs"], scale=0.1),
            "0.gate_w": rand(cfg["di"], cfg["hs"]),
            "0.up_w": rand(cfg["di"], cfg["hs"]),
            "0.down_w": rand(cfg["hs"], cfg["di"]),
            "0.qkv_w": rand(qkv_dim, cfg["hs"]),
            "0.z_w": rand(val_dim, cfg["hs"]),
            "0.a_w": rand(cfg["lv_heads"], cfg["hs"]),
            "0.b_w": rand(cfg["lv_heads"], cfg["hs"]),
            "0.o_w": rand(cfg["hs"], val_dim),
            "0.norm_w": ones(cfg["lv_dim"]) + rand(cfg["lv_dim"], scale=0.1),
            "0.dt_bias": rand(cfg["lv_heads"], scale=0.1),
            "0.a_log": torch.linspace(-2.0, -0.5, cfg["lv_heads"], dtype=torch.float32, device=pt_dev),
            "0.conv_w": rand(qkv_dim, 1, cfg["linear_conv_kernel_dim"], scale=0.2),
            "1.attn_norm_w": ones(cfg["hs"]) + rand(cfg["hs"], scale=0.1),
            "1.mlp_norm_w": ones(cfg["hs"]) + rand(cfg["hs"], scale=0.1),
            "1.gate_w": rand(cfg["di"], cfg["hs"]),
            "1.up_w": rand(cfg["di"], cfg["hs"]),
            "1.down_w": rand(cfg["hs"], cfg["di"]),
            "1.q_w": rand(cfg["nh"] * cfg["dh"] * 2, cfg["hs"]),
            "1.k_w": rand(cfg["nkvh"] * cfg["dh"], cfg["hs"]),
            "1.v_w": rand(cfg["nkvh"] * cfg["dh"], cfg["hs"]),
            "1.o_w": rand(cfg["hs"], cfg["nh"] * cfg["dh"]),
            "1.q_norm_w": ones(cfg["dh"]) + rand(cfg["dh"], scale=0.1),
            "1.k_norm_w": ones(cfg["dh"]) + rand(cfg["dh"], scale=0.1),
        }

        meta = Qwen3_5Meta()
        meta.dtype = dtype
        meta.nlayer = 2
        meta.hs = cfg["hs"]
        meta.nh = cfg["nh"]
        meta.nkvh = cfg["nkvh"]
        meta.dh = cfg["dh"]
        meta.di = cfg["di"]
        meta.maxseq = cfg["maxseq"]
        meta.voc = cfg["voc"]
        meta.epsilon = cfg["eps"]
        meta.theta = cfg["theta"]
        meta.end_token = 63
        meta.tie_word_embeddings = True
        meta.full_attention_interval = 2
        meta.linear_num_key_heads = cfg["lk_heads"]
        meta.linear_num_value_heads = cfg["lv_heads"]
        meta.linear_key_head_dim = cfg["lk_dim"]
        meta.linear_value_head_dim = cfg["lv_dim"]
        meta.linear_conv_kernel_dim = cfg["linear_conv_kernel_dim"]
        meta.partial_rotary_factor = cfg["partial_rotary_factor"]
        meta.mrope_interleaved = cfg["mrope_interleaved"]
        meta.mrope_section_t, meta.mrope_section_h, meta.mrope_section_w = cfg["mrope_section"]

        layer_types = [Qwen3_5LayerType.LINEAR_ATTENTION, Qwen3_5LayerType.FULL_ATTENTION]
        model = Qwen3_5Model(meta, layer_types, device, 0)
        model.set_weight("in_embed", self._to_wg(w["in_embed"], device, dtype))
        model.set_weight("out_norm_w", self._to_wg(w["out_norm_w"], device, dtype))

        for l in (0, 1):
            model.set_layer_weight("attn_norm_w", l, self._to_wg(w[f"{l}.attn_norm_w"], device, dtype))
            model.set_layer_weight("mlp_norm_w", l, self._to_wg(w[f"{l}.mlp_norm_w"], device, dtype))
            model.set_layer_weight("mlp_gate_w", l, self._to_wg(w[f"{l}.gate_w"], device, dtype))
            model.set_layer_weight("mlp_up_w", l, self._to_wg(w[f"{l}.up_w"], device, dtype))
            model.set_layer_weight("mlp_down_w", l, self._to_wg(w[f"{l}.down_w"], device, dtype))

        model.set_layer_weight("linear_attn_qkv_w", 0, self._to_wg(w["0.qkv_w"], device, dtype))
        model.set_layer_weight("linear_attn_z_w", 0, self._to_wg(w["0.z_w"], device, dtype))
        model.set_layer_weight("linear_attn_a_w", 0, self._to_wg(w["0.a_w"], device, dtype))
        model.set_layer_weight("linear_attn_b_w", 0, self._to_wg(w["0.b_w"], device, dtype))
        model.set_layer_weight("linear_attn_o_w", 0, self._to_wg(w["0.o_w"], device, dtype))
        model.set_layer_weight("linear_attn_norm_w", 0, self._to_wg(w["0.norm_w"], device, dtype))
        model.set_layer_weight("linear_attn_dt_bias", 0, self._to_wg(w["0.dt_bias"], device, dtype))
        model.set_layer_weight("linear_attn_a_log", 0, self._to_wg(w["0.a_log"], device, DataType.F32))
        model.set_layer_weight("linear_attn_conv_w", 0, self._to_wg(w["0.conv_w"], device, dtype))

        model.set_layer_weight("full_attn_q_w", 1, self._to_wg(w["1.q_w"], device, dtype))
        model.set_layer_weight("full_attn_k_w", 1, self._to_wg(w["1.k_w"], device, dtype))
        model.set_layer_weight("full_attn_v_w", 1, self._to_wg(w["1.v_w"], device, dtype))
        model.set_layer_weight("full_attn_o_w", 1, self._to_wg(w["1.o_w"], device, dtype))
        model.set_layer_weight("full_attn_q_norm_w", 1, self._to_wg(w["1.q_norm_w"], device, dtype))
        model.set_layer_weight("full_attn_k_norm_w", 1, self._to_wg(w["1.k_norm_w"], device, dtype))

        ref = _TinyHybridQwen3_5Ref(w, cfg)
        return model, ref, w, cfg

    def _run_multimodal_llm_checks(self, device: DeviceType, dtype: DataType, atol: float):
        model, ref, w, _ = self._build_synthetic_pair(device, dtype)
        pt_dev = "cuda" if device == DeviceType.NVIDIA else "cpu"

        # 1) Uniform 3D position_ids over token embeddings matches forward_logits(token_ids)
        token_ids = [1, 5, 9, 13, 21, 7]
        logits_ids = torch.from_dlpack(model.forward_logits(token_ids)).clone()
        embeds_from_ids = w["in_embed"][torch.tensor(token_ids, device=pt_dev)]
        embeds_snap = embeds_from_ids.clone()
        wg_embeds = Tensor.from_dlpack(embeds_from_ids)
        pos_1d = list(range(len(token_ids)))
        uniform_pos = pos_1d + pos_1d + pos_1d
        logits_uniform = torch.from_dlpack(model.forward_logits_embeds(wg_embeds, uniform_pos, 0)).clone()
        self.assertTrue(torch.equal(embeds_from_ids, embeds_snap))
        self.assertTrue(
            torch.allclose(logits_ids.float(), logits_uniform.float(), atol=atol, rtol=atol),
            msg=f"max diff={float((logits_ids - logits_uniform).abs().max())}",
        )

        # 2) Non-uniform 3D multimodal position_ids + fused vision-like embeddings vs PyTorch ref
        seqlen = 8
        mm_embeds = embeds_from_ids.new_empty(seqlen, w["in_embed"].shape[1])
        gen = torch.Generator(device="cpu").manual_seed(123)
        mm_embeds.copy_((torch.randn(seqlen, w["in_embed"].shape[1], generator=gen) * 0.2).to(mm_embeds))
        mm_snap = mm_embeds.clone()
        # Simulate 2 text tokens, 2x2 image tokens sharing T=2, H in {2,3}, W in {2,3}, then 2 text tokens
        pos_3d = torch.tensor(
            [
                [0, 1, 2, 2, 2, 2, 4, 5],  # T
                [0, 1, 2, 2, 3, 3, 4, 5],  # H
                [0, 1, 2, 3, 2, 3, 4, 5],  # W
            ],
            dtype=torch.int64,
            device=pt_dev,
        )
        rope_delta = (4 - seqlen)  # e.g. 6 - 8 = -2 (simulating 2D grid compressing positions)
        ref.reset()
        ref_logits = ref.step(mm_embeds, pos_3d)
        wg_mm = Tensor.from_dlpack(mm_embeds)
        wg_logits = torch.from_dlpack(
            model.forward_logits_embeds(wg_mm, pos_3d.cpu().reshape(-1).tolist(), rope_delta)
        ).clone()
        self.assertTrue(torch.equal(mm_embeds, mm_snap))
        self.assertEqual(model.cache_len(), seqlen)
        self.assertEqual(model.rope_delta(), rope_delta)
        self.assertTrue(
            torch.allclose(wg_logits.float(), ref_logits.float(), atol=atol, rtol=atol),
            msg=f"max diff={float((wg_logits.float() - ref_logits.float()).abs().max())}",
        )

        # 3) infer_embeds + multiple greedy decode steps (with negative rope_delta and CUDA Graph)
        model.reset_cache()
        self.assertEqual(model.cache_len(), 0)
        self.assertEqual(model.rope_delta(), 0)
        ref.reset()
        ref_first_logits = ref.step(mm_embeds, pos_3d)[-1]
        ref_tok = int(torch.argmax(ref_first_logits.float()).item())
        wg_tok = int(model.infer_embeds(wg_mm, pos_3d.cpu().reshape(-1).tolist(), rope_delta, 1, 1.0, 0.0))
        self.assertEqual(wg_tok, ref_tok)
        self.assertEqual(model.cache_len(), seqlen)
        self.assertEqual(model.rope_delta(), rope_delta)

        for step in range(4):
            cur_cache_len = seqlen + step
            rope_pos = cur_cache_len + rope_delta
            step_pos = torch.full((3, 1), rope_pos, dtype=torch.int64, device=pt_dev)
            ref_next_logits = ref.step(w["in_embed"][ref_tok : ref_tok + 1], step_pos)[0]
            ref_tok = int(torch.argmax(ref_next_logits.float()).item())
            wg_tok = int(model.infer([wg_tok], 1, 1.0, 0.0))
            self.assertEqual(wg_tok, ref_tok, msg=f"decode step {step} mismatch")

    def test_mrope_config_parsing(self):
        meta = parse_qwen3_5_text_meta(
            {
                "num_hidden_layers": 4,
                "hidden_size": 2048,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 256,
                "rope_parameters": {
                    "mrope_interleaved": True,
                    "mrope_section": [11, 11, 10],
                    "partial_rotary_factor": 0.25,
                    "rope_theta": 10000000,
                },
            }
        )
        self.assertTrue(meta.mrope_interleaved)
        self.assertEqual(meta.mrope_section, (11, 11, 10))

    def test_qwen3_5_multimodal_llm_cpu(self):
        self._run_multimodal_llm_checks(DeviceType.CPU, DataType.F32, atol=1e-4)

    def test_qwen3_5_multimodal_llm_cuda(self):
        if RuntimeAPI(DeviceType.NVIDIA).get_device_count() == 0 or not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        self._run_multimodal_llm_checks(DeviceType.NVIDIA, DataType.BF16, atol=3e-2)


def _pt_vision_grid_precompute(grid_thw: torch.Tensor, side: int, merge: int, head_dim: int, theta: float):
    spatial_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, spatial_dim, 2, dtype=torch.float32, device=grid_thw.device) / spatial_dim))
    all_idx, all_w, all_pos, seqlens = [], [], [], []
    for t, h, w in grid_thw.tolist():
        within = torch.arange(h * w, device=grid_thw.device)
        blocks_w = w // merge
        in_col = within % merge
        in_row = (within // merge) % merge
        block_col = (within // (merge * merge)) % blocks_w
        block_row = within // (merge * merge * blocks_w)
        row = block_row * merge + in_row
        col = block_col * merge + in_col

        def axis_taps(idx_1d, size):
            src = idx_1d.float() * (side - 1) / max(size - 1, 1)
            fl = torch.floor(src)
            offsets = torch.tensor([0, 1], device=grid_thw.device)
            taps = (fl.long()[:, None] + offsets).clamp(0, side - 1)
            dist = (src[:, None] - fl[:, None] - offsets).abs()
            wts = (1.0 - dist).clamp(min=0.0)
            return taps, wts

        ht, hw_t = axis_taps(row, h)
        wt, ww_t = axis_taps(col, w)
        idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
        wts = (hw_t[:, :, None] * ww_t[:, None, :]).reshape(-1, 4)
        pos_hw = torch.stack([row, col], dim=-1)
        all_idx.append(idx.repeat(t, 1))
        all_w.append(wts.repeat(t, 1))
        all_pos.append(pos_hw.repeat(t, 1))
        seqlens.extend([h * w] * t)

    idx = torch.cat(all_idx, dim=0)
    wts = torch.cat(all_w, dim=0)
    pos = torch.cat(all_pos, dim=0)
    freqs = pos[..., None].float() * inv_freq
    freq_hw = torch.cat([freqs[:, 0], freqs[:, 1]], dim=-1)
    emb = torch.cat([freq_hw, freq_hw], dim=-1)
    cu = F.pad(torch.tensor(seqlens, dtype=torch.int32, device=grid_thw.device).cumsum(0), (1, 0), value=0)
    return idx, wts, emb.cos(), emb.sin(), cu


def _pt_vision_forward(pixel_values: torch.Tensor, grid_thw: torch.Tensor, w: dict[str, torch.Tensor], cfg: dict) -> torch.Tensor:
    eps = cfg["eps"]
    merge = cfg["spatial_merge_size"]
    side = int(cfg["num_position_embeddings"] ** 0.5)
    head_dim = cfg["hidden_size"] // cfg["num_heads"]
    idx, wts, cos, sin, cu = _pt_vision_grid_precompute(grid_thw, side, merge, head_dim, cfg["rope_theta"])

    patch_in = pixel_values.view(-1, cfg["in_channels"], cfg["temporal_patch_size"], cfg["patch_size"], cfg["patch_size"])
    x = F.conv3d(
        patch_in,
        w["patch_embed_w"],
        w["patch_embed_b"],
        stride=(cfg["temporal_patch_size"], cfg["patch_size"], cfg["patch_size"]),
    ).view(-1, cfg["hidden_size"])
    pe = (w["pos_embed_w"][idx] * wts[:, :, None]).sum(dim=1).to(x.dtype)
    x = x + pe

    def rotate_half(t):
        h = t.shape[-1] // 2
        return torch.cat((-t[..., h:], t[..., :h]), dim=-1)

    for b in range(cfg["depth"]):
        xn = F.layer_norm(x.float(), (cfg["hidden_size"],), w[f"{b}.norm1_w"].float(), w[f"{b}.norm1_b"].float(), eps).to(x.dtype)
        qkv = F.linear(xn, w[f"{b}.attn_qkv_w"], w[f"{b}.attn_qkv_b"]).reshape(x.shape[0], 3, cfg["num_heads"], head_dim)
        q, k, v = qkv.permute(1, 0, 2, 3).unbind(0)
        q = (q.float() * cos[:, None, :] + rotate_half(q.float()) * sin[:, None, :]).to(x.dtype)
        k = (k.float() * cos[:, None, :] + rotate_half(k.float()) * sin[:, None, :]).to(x.dtype)

        chunks = []
        for s_idx in range(len(cu) - 1):
            s0, s1 = int(cu[s_idx].item()), int(cu[s_idx + 1].item())
            qs = q[s0:s1].transpose(0, 1).float()
            ks = k[s0:s1].transpose(0, 1).float()
            vs = v[s0:s1].transpose(0, 1).float()
            scores = torch.matmul(qs, ks.transpose(-1, -2)) * (head_dim ** -0.5)
            probs = F.softmax(scores, dim=-1)
            attn = torch.matmul(probs, vs).transpose(0, 1).contiguous().to(x.dtype)
            chunks.append(attn)
        attn_flat = torch.cat(chunks, dim=0).reshape(x.shape[0], cfg["hidden_size"])
        x = x + F.linear(attn_flat, w[f"{b}.attn_proj_w"], w[f"{b}.attn_proj_b"])

        xn2 = F.layer_norm(x.float(), (cfg["hidden_size"],), w[f"{b}.norm2_w"].float(), w[f"{b}.norm2_b"].float(), eps).to(x.dtype)
        mid = F.gelu(F.linear(xn2, w[f"{b}.mlp_fc1_w"], w[f"{b}.mlp_fc1_b"]), approximate="tanh")
        x = x + F.linear(mid, w[f"{b}.mlp_fc2_w"], w[f"{b}.mlp_fc2_b"])

    xm = F.layer_norm(x.float(), (cfg["hidden_size"],), w["merger_norm_w"].float(), w["merger_norm_b"].float(), eps).to(x.dtype)
    xm = xm.view(-1, cfg["hidden_size"] * merge * merge)
    xm = F.gelu(F.linear(xm, w["merger_fc1_w"], w["merger_fc1_b"]), approximate="none")
    return F.linear(xm, w["merger_fc2_w"], w["merger_fc2_b"])


class TestQwen3_5VisionModel(unittest.TestCase):
    def _run_vision_checks(self, device: DeviceType, dtype: DataType, atol: float):
        pt_dtype = torch.float32 if dtype == DataType.F32 else torch.bfloat16
        pt_dev = "cuda" if device == DeviceType.NVIDIA else "cpu"
        gen = torch.Generator(device="cpu").manual_seed(99)

        def rand(*shape, scale=0.08):
            return (torch.randn(*shape, generator=gen, dtype=torch.float32) * scale).to(device=pt_dev, dtype=pt_dtype)

        def ones(*shape):
            return torch.ones(*shape, device=pt_dev, dtype=pt_dtype)

        cfg = {
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 96,
            "num_position_embeddings": 16,
            "eps": 1e-6,
            "rope_theta": 10000.0,
        }
        patch_in_dim = cfg["in_channels"] * cfg["temporal_patch_size"] * cfg["patch_size"] * cfg["patch_size"]
        merged_dim = cfg["hidden_size"] * (cfg["spatial_merge_size"] ** 2)
        w = {
            "patch_embed_w": rand(cfg["hidden_size"], cfg["in_channels"], cfg["temporal_patch_size"], cfg["patch_size"], cfg["patch_size"], scale=0.1),
            "patch_embed_b": rand(cfg["hidden_size"], scale=0.05),
            "pos_embed_w": rand(cfg["num_position_embeddings"], cfg["hidden_size"], scale=0.1),
            "merger_norm_w": ones(cfg["hidden_size"]) + rand(cfg["hidden_size"], scale=0.05),
            "merger_norm_b": rand(cfg["hidden_size"], scale=0.05),
            "merger_fc1_w": rand(merged_dim, merged_dim, scale=0.05),
            "merger_fc1_b": rand(merged_dim, scale=0.05),
            "merger_fc2_w": rand(cfg["out_hidden_size"], merged_dim, scale=0.05),
            "merger_fc2_b": rand(cfg["out_hidden_size"], scale=0.05),
        }
        for b in range(cfg["depth"]):
            w[f"{b}.norm1_w"] = ones(cfg["hidden_size"]) + rand(cfg["hidden_size"], scale=0.05)
            w[f"{b}.norm1_b"] = rand(cfg["hidden_size"], scale=0.05)
            w[f"{b}.norm2_w"] = ones(cfg["hidden_size"]) + rand(cfg["hidden_size"], scale=0.05)
            w[f"{b}.norm2_b"] = rand(cfg["hidden_size"], scale=0.05)
            w[f"{b}.attn_qkv_w"] = rand(3 * cfg["hidden_size"], cfg["hidden_size"])
            w[f"{b}.attn_qkv_b"] = rand(3 * cfg["hidden_size"], scale=0.05)
            w[f"{b}.attn_proj_w"] = rand(cfg["hidden_size"], cfg["hidden_size"])
            w[f"{b}.attn_proj_b"] = rand(cfg["hidden_size"], scale=0.05)
            w[f"{b}.mlp_fc1_w"] = rand(cfg["intermediate_size"], cfg["hidden_size"])
            w[f"{b}.mlp_fc1_b"] = rand(cfg["intermediate_size"], scale=0.05)
            w[f"{b}.mlp_fc2_w"] = rand(cfg["hidden_size"], cfg["intermediate_size"])
            w[f"{b}.mlp_fc2_b"] = rand(cfg["hidden_size"], scale=0.05)

        meta = Qwen3_5VisionMeta()
        meta.dtype = dtype
        meta.depth = cfg["depth"]
        meta.hidden_size = cfg["hidden_size"]
        meta.intermediate_size = cfg["intermediate_size"]
        meta.num_heads = cfg["num_heads"]
        meta.in_channels = cfg["in_channels"]
        meta.patch_size = cfg["patch_size"]
        meta.temporal_patch_size = cfg["temporal_patch_size"]
        meta.spatial_merge_size = cfg["spatial_merge_size"]
        meta.out_hidden_size = cfg["out_hidden_size"]
        meta.num_position_embeddings = cfg["num_position_embeddings"]
        meta.layer_norm_eps = cfg["eps"]
        meta.rope_theta = cfg["rope_theta"]

        vit = Qwen3_5VisionModel(meta, device, 0)
        for name in (
            "patch_embed_w", "patch_embed_b", "pos_embed_w",
            "merger_norm_w", "merger_norm_b", "merger_fc1_w", "merger_fc1_b", "merger_fc2_w", "merger_fc2_b",
        ):
            vit.set_weight(name, TestQwen3_5MultimodalLLM._to_wg(w[name], device, dtype))
        for b in range(cfg["depth"]):
            for name in (
                "norm1_w", "norm1_b", "norm2_w", "norm2_b",
                "attn_qkv_w", "attn_qkv_b", "attn_proj_w", "attn_proj_b",
                "mlp_fc1_w", "mlp_fc1_b", "mlp_fc2_w", "mlp_fc2_b",
            ):
                vit.set_block_weight(name, b, TestQwen3_5MultimodalLLM._to_wg(w[f"{b}.{name}"], device, dtype))

        # Mix a non-tile-multiple >32 image (6x6=36) and a 2-frame non-square video (2x4x6=48) -> 84 patches -> 21 tokens
        grid_thw = torch.tensor([[1, 6, 6], [2, 4, 6]], dtype=torch.int64, device=pt_dev)
        pixel_values = rand(int(grid_thw.prod(dim=1).sum().item()), patch_in_dim, scale=0.5)
        ref_out = _pt_vision_forward(pixel_values, grid_thw, w, cfg)
        wg_out = torch.from_dlpack(
            vit.forward(Tensor.from_dlpack(pixel_values), grid_thw.cpu().reshape(-1).tolist())
        ).clone()
        self.assertEqual(tuple(wg_out.shape), tuple(ref_out.shape))
        self.assertTrue(
            torch.allclose(wg_out.float(), ref_out.float(), atol=atol, rtol=atol),
            msg=f"max diff={float((wg_out.float() - ref_out.float()).abs().max())}",
        )

    def _run_scatter_checks(self, device: DeviceType, dtype: DataType):
        pt_dtype = torch.float32 if dtype == DataType.F32 else torch.bfloat16
        pt_dev = "cuda" if device == DeviceType.NVIDIA else "cpu"
        meta = Qwen3_5Meta()
        meta.dtype = dtype
        meta.nlayer = 0
        meta.hs = 64
        meta.voc = 32
        meta.maxseq = 32
        model = Qwen3_5Model(meta, [], device, 0)
        in_embed = torch.arange(32 * 64, dtype=torch.float32, device=pt_dev).reshape(32, 64).to(pt_dtype) * 0.01
        model.set_weight("in_embed", TestQwen3_5MultimodalLLM._to_wg(in_embed, device, dtype))

        img_tok, vid_tok = 9001, 9002
        token_ids = [1, img_tok, img_tok, 5, vid_tok, vid_tok, vid_tok, 7]
        img_emb = torch.randn(2, 64, dtype=pt_dtype, device=pt_dev)
        vid_emb = torch.randn(3, 64, dtype=pt_dtype, device=pt_dev)
        built = torch.from_dlpack(
            model.build_multimodal_embeds(
                token_ids,
                Tensor.from_dlpack(img_emb),
                img_tok,
                Tensor.from_dlpack(vid_emb),
                vid_tok,
            )
        ).clone()
        expected = torch.stack(
            [in_embed[1], img_emb[0], img_emb[1], in_embed[5], vid_emb[0], vid_emb[1], vid_emb[2], in_embed[7]],
            dim=0,
        )
        self.assertTrue(torch.equal(built, expected))

    def test_qwen3_5_vision_and_scatter_cpu(self):
        self._run_vision_checks(DeviceType.CPU, DataType.F32, atol=1e-4)
        self._run_scatter_checks(DeviceType.CPU, DataType.F32)

    def test_qwen3_5_vision_and_scatter_cuda(self):
        if RuntimeAPI(DeviceType.NVIDIA).get_device_count() == 0 or not torch.cuda.is_available():
            self.skipTest("CUDA device unavailable")
        self._run_vision_checks(DeviceType.NVIDIA, DataType.BF16, atol=3e-2)
        self._run_scatter_checks(DeviceType.NVIDIA, DataType.BF16)


class TestQwen3_5MultimodalPython(unittest.TestCase):
    def test_parse_qwen3_5_vision_meta(self):
        self.assertIsNone(parse_qwen3_5_vision_meta({"text_config": {"hidden_size": 2048}}))
        self.assertIsNone(parse_qwen3_5_vision_meta({"vision_config": {"hidden_size": 1024}}))

        raw_config = {
            "image_token_id": 248056,
            "video_token_id": 248057,
            "vision_config": {
                "depth": 24,
                "hidden_size": 1024,
                "intermediate_size": 4096,
                "num_heads": 16,
                "in_channels": 3,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "out_hidden_size": 2048,
                "num_position_embeddings": 2304,
                "layer_norm_eps": 1e-6,
                "rope_parameters": {"rope_theta": 10000.0},
            },
        }
        vmeta = parse_qwen3_5_vision_meta(raw_config)
        self.assertIsNotNone(vmeta)
        self.assertEqual(vmeta.dtype, DataType.BF16)
        self.assertEqual(vmeta.depth, 24)
        self.assertEqual(vmeta.hidden_size, 1024)
        self.assertEqual(vmeta.intermediate_size, 4096)
        self.assertEqual(vmeta.num_heads, 16)
        self.assertEqual(vmeta.in_channels, 3)
        self.assertEqual(vmeta.patch_size, 16)
        self.assertEqual(vmeta.temporal_patch_size, 2)
        self.assertEqual(vmeta.spatial_merge_size, 2)
        self.assertEqual(vmeta.out_hidden_size, 2048)
        self.assertEqual(vmeta.num_position_embeddings, 2304)
        self.assertAlmostEqual(vmeta.layer_norm_eps, 1e-6)
        self.assertAlmostEqual(vmeta.rope_theta, 10000.0)
        self.assertEqual(vmeta.image_token_id, 248056)
        self.assertEqual(vmeta.video_token_id, 248057)

    def test_compute_qwen3_5_rope_index(self):
        # Pure text
        flat_pos, rope_delta = compute_qwen3_5_rope_index([10, 11, 12, 13])
        self.assertEqual(flat_pos, [0, 1, 2, 3] * 3)
        self.assertEqual(rope_delta, 0)

        # Single non-square image
        flat_pos, rope_delta = compute_qwen3_5_rope_index(
            [1, 2] + [248056] * 6 + [3, 4],
            image_grid_thw=[(1, 4, 6)],
            spatial_merge_size=2,
        )
        self.assertEqual(
            flat_pos,
            [0, 1, 2, 2, 2, 2, 2, 2, 5, 6]
            + [0, 1, 2, 2, 2, 3, 3, 3, 5, 6]
            + [0, 1, 2, 3, 4, 2, 3, 4, 5, 6],
        )
        self.assertEqual(rope_delta, -3)

        # Multi-image interleaved
        flat_pos, rope_delta = compute_qwen3_5_rope_index(
            [10] + [248056] * 4 + [20, 21] + [248056] * 3 + [30],
            image_grid_thw=[(1, 4, 4), (1, 2, 6)],
            spatial_merge_size=2,
        )
        self.assertEqual(
            flat_pos,
            [0, 1, 1, 1, 1, 3, 4, 5, 5, 5, 8]
            + [0, 1, 1, 2, 2, 3, 4, 5, 5, 5, 8]
            + [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8],
        )
        self.assertEqual(rope_delta, -2)

        # Multi-frame timestamped video
        flat_pos, rope_delta = compute_qwen3_5_rope_index(
            [100] + [248057] * 6 + [101, 102] + [248057] * 6 + [103],
            video_grid_thw=[(2, 4, 6)],
            spatial_merge_size=2,
        )
        self.assertEqual(
            flat_pos,
            [0, 1, 1, 1, 1, 1, 1, 4, 5, 6, 6, 6, 6, 6, 6, 9]
            + [0, 1, 1, 1, 2, 2, 2, 4, 5, 6, 6, 6, 7, 7, 7, 9]
            + [0, 1, 2, 3, 1, 2, 3, 4, 5, 6, 7, 8, 6, 7, 8, 9],
        )
        self.assertEqual(rope_delta, -6)

        # Mixed image + video
        flat_pos, rope_delta = compute_qwen3_5_rope_index(
            [1] + [248056] * 4 + [2] + [248057] * 2 + [3] + [248057] * 2 + [4],
            image_grid_thw=[(1, 4, 4)],
            video_grid_thw=[(2, 2, 4)],
            spatial_merge_size=2,
        )
        self.assertEqual(
            flat_pos,
            [0, 1, 1, 1, 1, 3, 4, 4, 6, 7, 7, 9]
            + [0, 1, 1, 2, 2, 3, 4, 4, 6, 7, 7, 9]
            + [0, 1, 2, 1, 2, 3, 4, 5, 6, 7, 8, 9],
        )
        self.assertEqual(rope_delta, -2)

        # Validation error checks
        with self.assertRaises(ValueError):
            compute_qwen3_5_rope_index([248056, 248056], image_grid_thw=[(1, 4, 4)])
        with self.assertRaises(ValueError):
            compute_qwen3_5_rope_index([1, 2], image_grid_thw=[(1, 4, 4)])


if __name__ == "__main__":
    unittest.main()
