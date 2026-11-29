import argparse
import json
import logging
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
import wginfer
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from wginfer.core import RuntimeAPI
from wginfer.models._config import load_model_config, resolve_model_config
from wginfer.models.registry import infer_model_type

if __package__:
    from .test_utils import torch_device, wginfer_device
else:
    from test_utils import torch_device, wginfer_device

RESULT_JSON_PREFIX = "__RESULT_JSON__="

logging.getLogger("transformers.dynamic_module_utils").setLevel(logging.ERROR)


def is_gpu_device(device_name):
    return device_name in {"nvidia", "metax"}


def output_lengths(text):
    try:
        lengths = [int(item) for item in text.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated positive output lengths") from exc
    if not lengths or min(lengths) < 1:
        raise argparse.ArgumentTypeError("output lengths must be positive")
    return lengths


def resolve_model_path(model_path):
    model_path = os.path.expanduser(model_path)
    if os.path.isdir(model_path):
        print(f"Loading model from local path: {model_path}")
        return model_path
    print(f"Loading model from Hugging Face: {model_path}")
    return snapshot_download(model_path)


def load_hf_model(model_path, device_name):
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
    return model.to(torch_device(device_name)).eval()


def sync_torch(device_name):
    if is_gpu_device(device_name):
        torch.cuda.synchronize()


def sync_wginfer(device_name):
    RuntimeAPI(wginfer_device(device_name)).device_synchronize()


def random_inputs(tokenizer, vocab_size, isl, warmup, repeat, seed):
    special_ids = set(tokenizer.all_special_ids)
    special_ids.update(i for i, token in tokenizer.added_tokens_decoder.items() if token.special)
    vocabulary = sorted({i for i in tokenizer.get_vocab().values() if 0 <= i < vocab_size and i not in special_ids})
    if not vocabulary:
        raise ValueError("random dataset needs at least one non-special token in the model vocabulary")
    rng = random.Random(seed)
    # Draw measured requests first so changing the warmup count preserves the measured inputs.
    measured = [rng.choices(vocabulary, k=isl) for _ in range(repeat)]
    warmups = [rng.choices(vocabulary, k=isl) for _ in range(warmup)]
    return warmups + measured


@dataclass
class RequestTiming:
    start: float
    end: float
    token_times: list[float]
    output_ids: list[int]


class TokenTimingStreamer:
    """Transformers sends the prompt first, then generated token IDs on the host."""

    def __init__(self):
        self.expect_prompt = True
        self.token_times = []

    def put(self, token_ids):
        if self.expect_prompt:
            self.expect_prompt = False
            return
        self.token_times.extend([time.perf_counter()] * token_ids.numel())

    def end(self):
        pass


def run_torch_case(tokenizer, model, input_ids, osl, args):
    inputs = torch.tensor(input_ids, dtype=torch.int64, device=model.device).unsqueeze(0)
    attention_mask = torch.ones_like(inputs)
    stop_options = {"eos_token_id": None} if args.ignore_eos else {}
    streamer = TokenTimingStreamer()

    sync_torch(args.device)
    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            attention_mask=attention_mask,
            max_new_tokens=osl,
            top_k=args.top_k,
            top_p=args.top_p,
            temperature=args.temperature,
            pad_token_id=tokenizer.eos_token_id,
            streamer=streamer,
            return_dict_in_generate=False,
            **stop_options,
        )
    sync_torch(args.device)
    end = time.perf_counter()
    if len(streamer.token_times) != outputs.shape[-1] - len(input_ids):
        raise RuntimeError("Transformers stream and generated sequence disagree on output token count")
    return RequestTiming(start, end, streamer.token_times, outputs[0, len(input_ids):].tolist())


def run_wginfer_case(model, input_ids, osl, args):
    sync_wginfer(args.device)
    start = time.perf_counter()
    stream = model.generate_stream(
        input_ids, max_new_tokens=osl, top_k=args.top_k, top_p=args.top_p,
        temperature=args.temperature, ignore_eos=args.ignore_eos,
    )
    token_times, output_ids = [], []
    for token_id in stream:
        token_times.append(time.perf_counter())
        output_ids.append(token_id)
    sync_wginfer(args.device)
    return RequestTiming(start, time.perf_counter(), token_times, output_ids)


def distribution(samples, scale=1.0):
    if not samples:
        return {"count": 0, "mean": None, "p50": None, "p90": None, "p95": None, "p99": None, "max": None}
    values = np.asarray(samples)
    p90, p95, p99 = (np.percentile(values, [90, 95, 99]) * scale).tolist()
    return {
        "count": len(samples), "mean": float(values.mean()) * scale, "p50": float(np.median(values)) * scale,
        "p90": p90, "p95": p95, "p99": p99, "max": float(values.max()) * scale,
    }


def summarize(requests, isl, tokenizer):
    e2el_s, ttft_s, tpot_s, itl_s, output_rates = [], [], [], [], []
    tokens_per_second, requests_per_second = Counter(), Counter()
    # Exclude warmup, model loading and result processing from the measured wall-clock window.
    start = requests[0].start
    duration = requests[-1].end - start
    generated = retokenized = 0
    for request in requests:
        tokens = request.token_times
        elapsed = request.end - request.start
        e2el_s.append(elapsed)
        output_rates.append(len(tokens) / elapsed)
        generated += len(tokens)
        text = tokenizer.decode(request.output_ids, skip_special_tokens=True)
        retokenized += len(tokenizer.encode(text, add_special_tokens=False))
        # SGLang counts the requests touching each one-second bucket, including both ends.
        requests_per_second.update(range(int(request.start - start), int(request.end - start) + 1))
        if not tokens:
            continue
        token_time = tokens[0]
        tokens_per_second[int(token_time - start)] += 1
        ttft = token_time - request.start
        ttft_s.append(ttft)
        if len(tokens) > 1:
            tpot_s.append((elapsed - ttft) / (len(tokens) - 1))
        # SGLang splits the gap over each arriving chunk and accumulates those intervals for the peak.
        for (previous, _), (arrival, size) in pairwise(Counter(tokens).items()):
            gap = (arrival - previous) / size
            itl_s.extend([gap] * size)
            for _ in range(size):
                token_time += gap
                tokens_per_second[int(token_time - start)] += 1

    total_input = isl * len(requests)
    metrics = {
        "e2el_ms": distribution(e2el_s, 1000), "ttft_ms": distribution(ttft_s, 1000),
        "tpot_ms": distribution(tpot_s, 1000), "itl_ms": distribution(itl_s, 1000),
        "output_tok_s_per_request": distribution(output_rates),
    }
    return {
        "requests": len(requests), "duration_s": duration, "input_tokens": isl,
        "total_input_tokens": total_input, "total_output_tokens": generated,
        "retokenized_output_tokens": retokenized,
        "peak_output_tokens_per_sec": float(max(tokens_per_second.values(), default=0)),
        "peak_concurrent_requests": max(requests_per_second.values()),
        "concurrency": float(np.sum(e2el_s)) / duration,
        "mean_new_tokens": generated / len(requests), "mean_ms": metrics["e2el_ms"]["mean"],
        "requests_per_sec": len(requests) / duration, "input_tokens_per_sec": total_input / duration,
        "tokens_per_sec": generated / duration, "total_tokens_per_sec": (total_input + generated) / duration,
        "metrics": metrics,
    }


def benchmark_backend(args, tokenizer, model, prompts):
    if args.backend_only == "torch":
        run_case = partial(run_torch_case, tokenizer, model)
    else:
        run_case = partial(run_wginfer_case, model)
    rows = {}
    for osl in args.osl:
        measured = []
        for trial, input_ids in enumerate(prompts):
            timing = run_case(input_ids, osl, args)
            new_tokens = len(timing.token_times)
            if args.ignore_eos and new_tokens != osl:
                raise RuntimeError(f"{args.backend_only} returned {new_tokens} tokens, expected {osl}")
            if trial >= args.warmup:
                measured.append(timing)
        rows[f"{args.dataset}::{osl}"] = summarize(measured, args.isl, tokenizer)
    return rows


def print_serving_result(backend, row):
    def field(label, value):
        if isinstance(value, float):
            value = f"{value:.2f}"
        print(f"{label + ':':<40} {value}")

    print("\n" + " Serving Benchmark Result ".center(50, "="))
    field("Backend", backend)
    field("Traffic request rate", "inf")
    field("Max request concurrency", 1)
    field("Successful requests", row["requests"])
    field("Benchmark duration (s)", row["duration_s"])
    field("Total input tokens", row["total_input_tokens"])
    field("Total input text tokens", row["total_input_tokens"])
    field("Total generated tokens", row["total_output_tokens"])
    field("Total generated tokens (retokenized)", row["retokenized_output_tokens"])
    field("Request throughput (req/s)", row["requests_per_sec"])
    field("Input token throughput (tok/s)", row["input_tokens_per_sec"])
    field("Output token throughput (tok/s)", row["tokens_per_sec"])
    field("Peak output token throughput (tok/s)", row["peak_output_tokens_per_sec"])
    field("Peak concurrent requests", row["peak_concurrent_requests"])
    field("Total token throughput (tok/s)", row["total_tokens_per_sec"])
    field("Concurrency", row["concurrency"])

    for section, label, key in (
        ("End-to-End Latency", "E2E Latency", "e2el_ms"),
        ("Time to First Token", "TTFT", "ttft_ms"),
        ("Time per Output Token (excl. 1st token)", "TPOT", "tpot_ms"),
        ("Inter-Token Latency", "ITL", "itl_ms"),
    ):
        print(section.center(50, "-"))
        stats = row["metrics"][key]
        for name, stat in (("Mean", "mean"), ("Median", "p50"), ("P90", "p90"), ("P95", "p95"), ("P99", "p99")):
            field(f"{name} {label} (ms)", stats[stat] or 0.0)
    field("Max ITL (ms)", row["metrics"]["itl_ms"]["max"] or 0.0)
    print("=" * 50)


def print_report(args, results):
    for osl in args.osl:
        key = f"{args.dataset}::{osl}"
        print(f"\nDataset={args.dataset} ISL={args.isl} OSL={osl} seed={args.seed}")
        for backend, rows in results.items():
            print_serving_result(backend, rows[key])
        if len(results) == 2:
            speedup = results["torch"][key]["mean_ms"] / results["wginfer"][key]["mean_ms"]
            print(f"Mean E2E latency speedup (Torch / wGInfer): {speedup:.2f}x")
            for backend, rows in results.items():
                rates = rows[key]["metrics"]["output_tok_s_per_request"]
                values = " / ".join(f"{rates[k]:.2f}" for k in ("mean", "p50", "p90", "p99"))
                print(f"{backend} output tok/s per request (Mean / P50 / P90 / P99): {values}")

    if len(results) < 2:
        return
    print("\n=== Throughput Summary ===")
    rates = {}
    for backend, rows in results.items():
        tokens = sum(row["total_output_tokens"] for row in rows.values())
        duration = sum(row["duration_s"] for row in rows.values())
        rates[backend] = tokens / duration
        print(f"{backend} overall output throughput: {rates[backend]:.2f} tok/s")
    if rates["torch"] > 0:
        print(f"Overall speedup: {rates['wginfer'] / rates['torch']:.2f}x")


def run_backend_only(args, model_path):
    config = resolve_model_config(load_model_config(model_path))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = random_inputs(tokenizer, config.text_config["vocab_size"], args.isl, args.warmup, args.repeat, args.seed)
    if args.backend_only == "torch":
        model = load_hf_model(model_path, args.device)
    else:
        model = wginfer.models.create_model(infer_model_type(config), model_path, wginfer_device(args.device))
        if isinstance(model, wginfer.models.Qwen3_5):
            # This model uploads its weights lazily. Finish loading before timing the first request.
            model._ensure_runtime_ready()
    return benchmark_backend(args, tokenizer, model, prompts)


def run_backend_subprocess(args, backend, model_path):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--backend-only",
        backend,
        "--device",
        args.device,
        "--dataset",
        args.dataset,
        "--seed",
        str(args.seed),
        "--isl",
        str(args.isl),
        "--osl",
        ",".join(map(str, args.osl)),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--temperature",
        str(args.temperature),
        "--model",
        str(model_path),
    ]
    if args.ignore_eos:
        cmd.append("--ignore-eos")

    print(f"Running {backend} benchmark...", flush=True)
    completed = subprocess.run(cmd, text=True, capture_output=True, env={**os.environ, "WGINFER_BENCHMARK_JSON": "1"})
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} subprocess failed with exit code {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
        )

    lines = completed.stdout.splitlines()
    for line in reversed(lines):
        if line.startswith(RESULT_JSON_PREFIX):
            payload = json.loads(line[len(RESULT_JSON_PREFIX):])
            return payload["rows"]

    raise RuntimeError(
        f"Failed to parse {backend} subprocess result.\nstdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark single-request Torch and wGInfer generation throughput and latency.")
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--dataset", choices=["random"], default="random", help="Generate random token IDs locally")
    parser.add_argument("--seed", type=int, default=42, help="Seed for generating identical inputs across backends")
    parser.add_argument("--isl", "--input-tokens", type=int, default=1024, help="Exact input length in tokens (default 1024)")
    parser.add_argument("--osl", "--max-new-tokens", type=output_lengths, default="32,64,128",
                        help="Output sequence lengths in tokens (comma-separated budgets, exact with --ignore-eos)")
    parser.add_argument("--ignore-eos", action="store_true", help="Generate the full output budget on both backends")
    parser.add_argument("--warmup", default=2, type=int)
    parser.add_argument("--repeat", default=3, type=int)
    parser.add_argument("--top-k", default=1, type=int)
    parser.add_argument("--top-p", default=1.0, type=float)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--backend-only", choices=["torch", "wginfer"], default=None)
    args = parser.parse_args()
    if args.isl < 1:
        parser.error("--isl must be positive")
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")

    model_path = resolve_model_path(args.model)
    if args.backend_only is not None:
        rows = run_backend_only(args, model_path)
        if os.environ.get("WGINFER_BENCHMARK_JSON") == "1":
            print(RESULT_JSON_PREFIX + json.dumps({"rows": rows}, allow_nan=False))
        else:
            print_report(args, {args.backend_only: rows})
        return

    torch_rows = run_backend_subprocess(args, "torch", model_path)
    wginfer_rows = run_backend_subprocess(args, "wginfer", model_path)
    print_report(args, {"torch": torch_rows, "wginfer": wginfer_rows})


if __name__ == "__main__":
    main()
