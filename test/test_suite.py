import gc
import importlib.util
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
from safetensors.torch import save_file

from wginfer.core import DataType, DeviceType, Ops, RuntimeAPI, Tensor
from wginfer.models.qwen3_5 import load_qwen3_5_weight_index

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

    def _build_client(self, token_sequence):
        chat_server = self.chat_server
        token_map = {10: None, 11: "你", 12: "好", 99: ""}

        class FakeTokenizer:
            def apply_chat_template(self, conversation, add_generation_prompt=True, tokenize=False):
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

        class FakeModel:
            def __init__(self):
                self.meta = SimpleNamespace(end_token=99)

            def generate_stream(self, inputs, max_new_tokens=128, top_k=1, top_p=1.0, temperature=1.0):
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
        engine.model_type = "qwen2"
        engine.tokenizer = FakeTokenizer()
        engine.model = FakeModel()
        engine._infer_lock = threading.Lock()
        app = chat_server.create_app(engine, served_model_name="wginfer-test")
        return TestClient(app)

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


if __name__ == "__main__":
    unittest.main()
