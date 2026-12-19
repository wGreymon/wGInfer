"""Tests for Qwen2 ragged/mixed continuous batch forward (infer_batch)."""

import tempfile
import unittest
from unittest import TestCase

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from wginfer.core import DeviceType
from wginfer.models import create_model
from wginfer._wginfer.models import Qwen2BatchItem


def build_models(directory, device, *, kv_page_size=4, kv_pool_pages=40, max_pos=256):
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
        torch.random.default_generator.manual_seed(17)
        reference = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    reference.save_pretrained(directory)
    engine = create_model("qwen2", directory, device, kv_page_size=kv_page_size, kv_pool_pages=kv_pool_pages)
    return reference, engine


def prompt_tokens(length, offset=0):
    return [(7 * (i + offset) + 3) % 96 for i in range(length)]


@torch.inference_mode()
def ref_next_token(reference, tokens):
    return int(reference(torch.tensor([tokens]), use_cache=False).logits[0, -1].argmax())


@torch.inference_mode()
def check_batched_decode_and_mixed(reference, engine):
    # Pure batched decode at B=1, 2, 4, 8 with uneven prompt histories.
    for batch_size in (1, 2, 4, 8):
        reqs = [engine.create_request() for _ in range(batch_size)]
        prefixes = [prompt_tokens(2 + b * 3, offset=b) for b in range(batch_size)]
        last_toks = []
        # Prefill individually first, then run 4 batched decode rounds.
        prefill_items = [Qwen2BatchItem(reqs[b], prefixes[b]) for b in range(batch_size)]
        last_toks = engine.infer_batch(prefill_items)
        for b in range(batch_size):
            assert last_toks[b] == ref_next_token(reference, prefixes[b]), (batch_size, b)

        for step in range(4):
            decode_items = []
            for b in range(batch_size):
                prefixes[b].append(last_toks[b])
                decode_items.append(Qwen2BatchItem(reqs[b], [last_toks[b]]))
            next_toks = engine.infer_batch(decode_items)
            for b in range(batch_size):
                expected = ref_next_token(reference, prefixes[b])
                assert next_toks[b] == expected, (batch_size, step, b, next_toks[b], expected)
            last_toks = next_toks

        for r in reqs:
            r.reset_cache()

    # Fragment pages first, then run mixed chunked prefill + decode in one batch.
    assert engine.model.kv_pool_stats()["free_pages"] == engine.model.kv_pool_stats()["total_pages"]
    a, b, c = engine.create_request(), engine.create_request(), engine.create_request()
    pref_a = prompt_tokens(5, offset=1)
    pref_b = prompt_tokens(11, offset=10)
    pref_c = prompt_tokens(7, offset=20)
    filler = engine.create_request()
    filler.infer(prompt_tokens(8, offset=50))

    tok_a = a.infer(pref_a)
    assert tok_a == ref_next_token(reference, pref_a)
    filler.reset_cache()  # leaves fragmented free pages in the pool

    # Round 1: a decodes, b prefills chunk [0:4] without logits, c prefills full prompt.
    out = engine.infer_batch([
        Qwen2BatchItem(a, [tok_a], compute_logits=True),
        Qwen2BatchItem(b, pref_b[:4], compute_logits=False),
        Qwen2BatchItem(c, pref_c, compute_logits=True),
    ])
    pref_a.append(tok_a)
    assert out[0] == ref_next_token(reference, pref_a)
    assert out[1] == -1
    assert out[2] == ref_next_token(reference, pref_c)

    # Round 2: b finishes prefill [4:11], c decodes, a decodes.
    tok_a, tok_c = out[0], out[2]
    pref_a.append(tok_a)
    pref_c.append(tok_c)
    out2 = engine.infer_batch([
        Qwen2BatchItem(b, pref_b[4:], compute_logits=True),
        Qwen2BatchItem(c, [tok_c], compute_logits=True),
        Qwen2BatchItem(a, [tok_a], compute_logits=True),
    ])
    assert out2[0] == ref_next_token(reference, pref_b)
    assert out2[1] == ref_next_token(reference, pref_c)
    assert out2[2] == ref_next_token(reference, pref_a)

    # Duplicate request rejection.
    with TestCase().assertRaisesRegex(ValueError, "duplicate request"):
        engine.infer_batch([Qwen2BatchItem(a, [1]), Qwen2BatchItem(a, [2])])

    # Atomic rollback when one item overflows the KV pool.
    stats_before = engine.model.kv_pool_stats()
    cached_before = (a.kv_cache_stats()["cached_tokens"], b.kv_cache_stats()["cached_tokens"], c.kv_cache_stats()["cached_tokens"])
    with TestCase().assertRaisesRegex(RuntimeError, "pool exhausted"):
        engine.infer_batch([
            Qwen2BatchItem(a, [out2[2]]),
            Qwen2BatchItem(b, prompt_tokens(170, offset=3)),
        ])
    assert engine.model.kv_pool_stats() == stats_before
    assert (a.kv_cache_stats()["cached_tokens"], b.kv_cache_stats()["cached_tokens"], c.kv_cache_stats()["cached_tokens"]) == cached_before

    # Mixed greedy + sampled batch.
    candidates = reference(torch.tensor([pref_b]), use_cache=False).logits[0, -1].topk(2).indices.tolist()
    pref_a.append(out2[2])
    pref_c.append(out2[1])
    mixed = engine.infer_batch([
        Qwen2BatchItem(a, [out2[2]], top_k=1, temperature=1.0),
        Qwen2BatchItem(b, [out2[0]], top_k=2, top_p=1.0, temperature=0.9),
        Qwen2BatchItem(c, [out2[1]], top_k=1, temperature=0.0),
    ])
    assert mixed[0] == ref_next_token(reference, pref_a)
    assert mixed[2] == ref_next_token(reference, pref_c)
    cand_b = reference(torch.tensor([pref_b + [out2[0]]]), use_cache=False).logits[0, -1].topk(2).indices.tolist()
    assert mixed[1] in cand_b, (mixed[1], cand_b, candidates)

    for r in (a, b, c):
        r.reset_cache()
    assert engine.model.kv_pool_stats()["free_pages"] == engine.model.kv_pool_stats()["total_pages"]


class Qwen2BatchTests(unittest.TestCase):
    def _run_for_device(self, device):
        with tempfile.TemporaryDirectory() as directory:
            reference, engine = build_models(directory, device)
            check_batched_decode_and_mixed(reference, engine)

    def test_cpu_batch(self):
        self._run_for_device(DeviceType.CPU)

    def test_nvidia_batch(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")
        self._run_for_device(DeviceType.NVIDIA)


if __name__ == "__main__":
    unittest.main(verbosity=2)
