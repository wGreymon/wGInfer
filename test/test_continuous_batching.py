"""Tests for ContinuousBatchingEngine scheduler (chunked prefill, preemption, cancellation)."""

import asyncio
import tempfile
import threading
import time
import unittest

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from wginfer.core import DeviceType
from wginfer.engine import ContinuousBatchingEngine, EngineConfig, SamplingParams
from wginfer.models import create_model


def build_tiny_qwen2(directory, device, *, kv_page_size=4, kv_pool_pages=64, max_pos=128):
    config = Qwen2Config(
        vocab_size=97,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=max_pos,
        tie_word_embeddings=False,
        eos_token_id=96,
        attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        ref = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    ref.save_pretrained(directory)
    model = create_model("qwen2", directory, device, kv_page_size=kv_page_size, kv_pool_pages=kv_pool_pages)
    return ref, model


def prompt_tokens(length, offset=0):
    return [(11 * (i + offset) + 5) % 95 for i in range(length)]


def reference_generate(model, prompt, max_new_tokens):
    out = model.generate(prompt, max_new_tokens=max_new_tokens, top_k=1, top_p=1.0, temperature=1.0, ignore_eos=True)
    return out[len(prompt):]


class ContinuousBatchingTests(unittest.TestCase):
    def _run_staggered_and_chunked(self, device):
        with tempfile.TemporaryDirectory() as directory:
            _, model = build_tiny_qwen2(directory, device, kv_page_size=4, kv_pool_pages=64)
            prompts = [prompt_tokens(5 + i * 4, offset=i * 7) for i in range(5)]
            max_news = [6, 10, 4, 8, 5]
            expected = [reference_generate(model, p, n) for p, n in zip(prompts, max_news)]

            cfg = EngineConfig(
                max_batch_size=8,
                max_num_batched_tokens=8,
                chunked_prefill_size=4,
                enable_chunked_prefill=True,
                kv_headroom_pages=1,
            )
            with ContinuousBatchingEngine(model, cfg) as engine:
                handles = []
                for p, n in zip(prompts, max_news):
                    handles.append(engine.submit(p, SamplingParams(max_new_tokens=n, ignore_eos=True)))
                    time.sleep(0.002)
                results = [h.result(timeout=15.0) for h in handles]
                for i, res in enumerate(results):
                    self.assertEqual(res.generated_ids, expected[i], f"mismatch on req {i}")
                    self.assertEqual(res.finish_reason, "length")
                stats = engine.stats()
                self.assertEqual(stats["kv_pool"]["free_pages"], stats["kv_pool"]["total_pages"])
                self.assertGreater(stats["total_steps"], 1)

    def _run_preemption(self, device):
        with tempfile.TemporaryDirectory() as directory:
            _, model = build_tiny_qwen2(directory, device, kv_page_size=4, kv_pool_pages=6, max_pos=64)
            prompts = [prompt_tokens(4, offset=i * 5) for i in range(4)]
            max_new = 7  # Each sequence needs 4+7=11 tokens (3 pages), 4*3=12 > 6 pages!
            expected = [reference_generate(model, p, max_new) for p in prompts]

            cfg = EngineConfig(
                max_batch_size=4,
                max_num_batched_tokens=32,
                chunked_prefill_size=8,
                enable_chunked_prefill=True,
                kv_headroom_pages=0,
            )
            with ContinuousBatchingEngine(model, cfg) as engine:
                results = engine.generate_batch(
                    prompts, [SamplingParams(max_new_tokens=max_new, ignore_eos=True)] * 4
                )
                for i, res in enumerate(results):
                    self.assertEqual(res.generated_ids, expected[i], f"preemption mismatch on req {i}")
                stats = engine.stats()
                self.assertGreaterEqual(stats["total_preemptions"], 1)
                self.assertEqual(stats["kv_pool"]["free_pages"], stats["kv_pool"]["total_pages"])

    def _run_cancellation_and_errors(self, device):
        with tempfile.TemporaryDirectory() as directory:
            _, model = build_tiny_qwen2(directory, device, kv_page_size=4, kv_pool_pages=16, max_pos=32)
            prompts = [prompt_tokens(5, offset=1), prompt_tokens(6, offset=9), prompt_tokens(4, offset=17)]
            exp0 = reference_generate(model, prompts[0], 8)
            exp2 = reference_generate(model, prompts[2], 8)

            cfg = EngineConfig(max_batch_size=4, max_num_batched_tokens=32, kv_headroom_pages=0)
            with ContinuousBatchingEngine(model, cfg) as engine:
                h0 = engine.submit(prompts[0], SamplingParams(max_new_tokens=8, ignore_eos=True))
                h1 = engine.submit(prompts[1], SamplingParams(max_new_tokens=8, ignore_eos=True))
                h2 = engine.submit(prompts[2], SamplingParams(max_new_tokens=8, ignore_eos=True))
                # Consume 2 tokens of h1 then cancel mid-stream.
                it1 = iter(h1)
                next(it1)
                next(it1)
                h1.cancel()

                self.assertEqual(h0.result(timeout=15.0).generated_ids, exp0)
                self.assertEqual(h2.result(timeout=15.0).generated_ids, exp2)
                self.assertEqual(h1.result(timeout=15.0).finish_reason, "cancelled")

                # Prompt exceeding maxseq fails cleanly without wedging the scheduler.
                bad = engine.submit(prompt_tokens(40), SamplingParams(max_new_tokens=4))
                with self.assertRaises(RuntimeError):
                    bad.result(timeout=5.0)
                good = engine.submit(prompts[0], SamplingParams(max_new_tokens=4, ignore_eos=True))
                self.assertEqual(good.result(timeout=15.0).generated_ids, exp0[:4])

                stats = engine.stats()
                self.assertEqual(stats["kv_pool"]["free_pages"], stats["kv_pool"]["total_pages"])

    def _run_async_stream(self, device):
        with tempfile.TemporaryDirectory() as directory:
            _, model = build_tiny_qwen2(directory, device, kv_page_size=4, kv_pool_pages=32)
            prompts = [prompt_tokens(6, offset=3), prompt_tokens(9, offset=15)]
            expected = [reference_generate(model, p, 6) for p in prompts]

            async def go():
                with ContinuousBatchingEngine(model, EngineConfig(max_batch_size=4)) as engine:
                    handles = [engine.submit(p, SamplingParams(max_new_tokens=6, ignore_eos=True)) for p in prompts]

                    async def collect(h):
                        toks = []
                        async for item in h.aiter():
                            if item.token_id is not None:
                                toks.append(item.token_id)
                        return toks

                    outs = await asyncio.gather(*(collect(h) for h in handles))
                    self.assertEqual(outs, expected)

            asyncio.run(go())

    def test_cpu(self):
        self._run_staggered_and_chunked(DeviceType.CPU)
        self._run_preemption(DeviceType.CPU)
        self._run_cancellation_and_errors(DeviceType.CPU)
        self._run_async_stream(DeviceType.CPU)

    def test_nvidia(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._run_staggered_and_chunked(DeviceType.NVIDIA)
        self._run_preemption(DeviceType.NVIDIA)
        self._run_cancellation_and_errors(DeviceType.NVIDIA)
        self._run_async_stream(DeviceType.NVIDIA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
