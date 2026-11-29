"""Offline Qwen2 cache regression and optional single-request timing."""

import argparse
import statistics
import tempfile
import time
from unittest import TestCase

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from wginfer.core import DataType, DeviceType, RuntimeAPI, Tensor
from wginfer.models import create_model


def build_models(directory, device):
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
        torch.random.default_generator.manual_seed(7)
        reference = Qwen2ForCausalLM(config).to(torch.bfloat16).eval()
    reference.save_pretrained(directory)
    engine = create_model("qwen2", directory, device)
    return reference, engine


def prompt_tokens(length):
    return [(7 * i + 3) % 96 for i in range(length)]


@torch.inference_mode()
def check_cache_and_generation(reference, engine):
    prompt = prompt_tokens(65)
    expected_ids = reference(torch.tensor([prompt]), use_cache=False).logits[0].argmax(-1).tolist()
    meta = engine.meta
    bytes_per_token = 2 * meta.nlayer * meta.nkvh * meta.dh * reference.dtype.itemsize
    dense_capacity = meta.maxseq * bytes_per_token

    # Chunk endpoints exercise prefill, prefill with history, and one-token decode.
    # Start with a short chunk so the same model must also grow its working storage.
    for endpoints in ((8, 63, 64, 65), (65,), (1, 2, 3, 65)):
        engine.model.reset_cache()
        assert engine.model.kv_cache_stats() == {"cached_tokens": 0, "reserved_bytes": dense_capacity}
        start = 0
        for end in endpoints:
            actual = engine.model.infer(prompt[start:end])
            assert actual == expected_ids[end - 1], (start, end, actual, expected_ids[end - 1])
            assert engine.model.kv_cache_stats() == {"cached_tokens": end, "reserved_bytes": dense_capacity}
            start = end

    # Both public generation paths must start a fresh request on the same instance.
    prompt = [9, 4, 6, 12]
    expected = []
    for _ in range(8):
        logits = reference(torch.tensor([prompt + expected]), use_cache=False).logits
        expected.append(int(logits[0, -1].argmax()))
        if expected[-1] == meta.end_token:
            break
    options = dict(max_new_tokens=8, top_k=1, top_p=1.0, temperature=1.0)
    assert engine.generate(prompt, **options) == prompt + expected
    assert list(engine.generate_stream(prompt, **options)) == expected

    # Sampling also consumes just the final row of a multi-token prefill.
    prompt = prompt_tokens(8)
    candidates = reference(torch.tensor([prompt]), use_cache=False).logits[0, -1].topk(2).indices.tolist()
    engine.model.reset_cache()
    assert engine.model.infer(prompt, top_k=2, top_p=1.0, temperature=0.8) in candidates
    cached = engine.model.kv_cache_stats()
    with TestCase().assertRaisesRegex(ValueError, "at least one input token"):
        engine.model.infer([])
    assert engine.model.kv_cache_stats() == cached
    return expected


@torch.inference_mode()
def check_optional_qkv_biases(reference, device):
    first, second = reference.model.layers
    for name in ("q_proj", "k_proj", "v_proj"):
        getattr(first.self_attn, name).bias = None
        bias = getattr(second.self_attn, name).bias
        bias.copy_(torch.linspace(-1, 1, bias.numel()))
    second.self_attn.k_proj.bias = None
    with tempfile.TemporaryDirectory() as directory:
        reference.save_pretrained(directory, max_shard_size="16KB")
        model = create_model("qwen2", directory, device).model
    # C++ callers can also represent an absent projection bias with an empty tensor.
    model.set_layer_weight("attn_k_b", 0, Tensor((0,), dtype=DataType.BF16, device=device))
    tokens = prompt_tokens(9)
    expected = reference(torch.tensor([tokens]), use_cache=False).logits[0].argmax(-1)
    assert model.infer(tokens[:-1]) == expected[-2].item()
    assert model.infer(tokens[-1:]) == expected[-1].item()


@torch.inference_mode()
def check_request_isolation(reference, engine):
    model = engine.model
    a, b = engine.create_request(), model.create_request()
    first, second = [9, 4, 6, 12], [13, 21, 8]
    def expected(tokens):
        return int(reference(torch.tensor([tokens]), use_cache=False).logits[0, -1].argmax())
    assert a.infer(first) == expected(first)
    assert b.infer(second) == expected(second)
    with TestCase().assertRaisesRegex(ValueError, "context length"):
        b.infer([1] * engine.meta.maxseq)
    assert b.kv_cache_stats()["cached_tokens"] == len(second)
    assert a.infer([15]) == expected(first + [15])
    a.reset_cache()
    assert a.kv_cache_stats()["cached_tokens"] == 0
    assert a.infer([31]) == expected([31])
    assert b.infer([7, 11]) == expected(second + [7, 11])
    del a
    assert b.infer([12]) == expected(second + [7, 11, 12])

    def greedy(prompt):
        return engine.generate(prompt, max_new_tokens=4, top_k=1, top_p=1, temperature=1)[len(prompt):]
    gold_a, gold_b = greedy(first), greedy(second)
    left = engine.generate_stream(first, max_new_tokens=4)
    right = engine.generate_stream(second, max_new_tokens=4)
    assert next(left) == gold_a[0] and next(right) == gold_b[0]
    left.close()
    assert list(right) == gold_b[1:]


def benchmark_generation(engine, device):
    api = RuntimeAPI(device)
    warmup, repeats, decode_steps = 2, 10, 8
    print(f"warmup={warmup} repeats={repeats} decode_steps={decode_steps}")
    for prompt_length in (8, 64, 120):
        prompt = prompt_tokens(prompt_length)
        prefill_ms, decode_ms = [], []
        for trial in range(warmup + repeats):
            engine.model.reset_cache()
            api.device_synchronize()
            start = time.perf_counter()
            token = engine.model.infer(prompt)
            api.device_synchronize()
            first_token = time.perf_counter()
            for _ in range(decode_steps):
                token = engine.model.infer([token])
            api.device_synchronize()
            end = time.perf_counter()
            if trial >= warmup:
                prefill_ms.append(1000 * (first_token - start))
                decode_ms.append(1000 * (end - first_token) / decode_steps)

        stats = engine.model.kv_cache_stats()
        assert stats["cached_tokens"] == prompt_length + decode_steps
        print(f"prompt={prompt_length} cached_tokens={stats['cached_tokens']} "
              f"kv_reserved_bytes={stats['reserved_bytes']}")
        for name, samples in (("prefill ms", prefill_ms), ("decode ms/token", decode_ms)):
            print(f"  {name}: median={statistics.median(samples):.3f} "
                  f"range=[{min(samples):.3f}, {max(samples):.3f}]")


def test_qwen2_cache():
    with tempfile.TemporaryDirectory() as directory:
        reference, engine = build_models(directory, DeviceType.CPU)
        check_cache_and_generation(reference, engine)
        check_request_isolation(reference, engine)
        check_optional_qkv_biases(reference, DeviceType.CPU)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "nvidia"), default="cpu")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    device = DeviceType.CPU if args.device == "cpu" else DeviceType.NVIDIA
    with tempfile.TemporaryDirectory() as directory:
        reference, engine = build_models(directory, device)
        output = check_cache_and_generation(reference, engine)
        check_request_isolation(reference, engine)
        check_optional_qkv_biases(reference, device)
        print(f"Qwen2 cache and greedy generation passed on {args.device}, output={output}")
        if args.benchmark:
            benchmark_generation(engine, device)
