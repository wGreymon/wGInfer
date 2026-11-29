import argparse
import json
import logging
import os
import random
import statistics
import subprocess
import sys
import time
from functools import partial
from pathlib import Path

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


def run_torch_case(tokenizer, model, input_ids, max_new_tokens, top_k, top_p, temperature, device_name,
                   ignore_eos=False):
    inputs = torch.tensor(input_ids, dtype=torch.int64, device=model.device).unsqueeze(0)
    attention_mask = torch.ones_like(inputs)
    stop_options = {"eos_token_id": None} if ignore_eos else {}

    sync_torch(device_name)
    start = time.perf_counter()
    with torch.no_grad():
        outputs = model.generate(
            inputs,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            top_k=top_k,
            top_p=top_p,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
            **stop_options,
        )
    sync_torch(device_name)
    out_tokens = outputs[0].tolist()
    return time.perf_counter() - start, len(out_tokens) - len(input_ids)


def run_wginfer_case(model, input_ids, max_new_tokens, top_k, top_p, temperature, device_name, ignore_eos=False):
    sync_wginfer(device_name)
    start = time.perf_counter()
    out_tokens = model.generate(
        input_ids,
        max_new_tokens=max_new_tokens,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        ignore_eos=ignore_eos,
    )
    sync_wginfer(device_name)
    return time.perf_counter() - start, len(out_tokens) - len(input_ids)


def benchmark_backend(args, tokenizer, model, prompts):
    run_case = partial(run_torch_case, tokenizer, model) if args.backend_only == "torch" else partial(run_wginfer_case, model)
    rows = {}
    for osl in args.osl:
        latencies = []
        generated = []
        for trial, input_ids in enumerate(prompts):
            elapsed, new_tokens = run_case(
                input_ids, osl, args.top_k, args.top_p, args.temperature, args.device, args.ignore_eos
            )
            if args.ignore_eos and new_tokens != osl:
                raise RuntimeError(f"{args.backend_only} returned {new_tokens} tokens, expected {osl}")
            if trial >= args.warmup:
                latencies.append(elapsed)
                generated.append(new_tokens)

        mean_s = statistics.mean(latencies)
        rows[(args.dataset, osl)] = {
            "input_tokens": args.isl,
            "mean_ms": mean_s * 1000.0,
            "mean_new_tokens": statistics.mean(generated),
            "tokens_per_sec": statistics.mean(generated) / mean_s if mean_s > 0 else 0.0,
        }
    return rows


def print_report(cases, torch_rows, wginfer_rows):
    print("\n=== Torch vs wGInfer Inference Benchmark ===")
    print("| Case | Input tokens | Torch out (mean) | Torch mean(ms) | Torch tok/s | "
          "wGInfer out (mean) | wGInfer mean(ms) | wGInfer tok/s | speedup |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    torch_total_tokens = 0.0
    wginfer_total_tokens = 0.0
    torch_total_seconds = 0.0
    wginfer_total_seconds = 0.0

    for case in cases:
        key = (case["prompt_name"], case["max_new_tokens"])
        torch_row = torch_rows[key]
        wginfer_row = wginfer_rows[key]
        speedup = torch_row["mean_ms"] / wginfer_row["mean_ms"] if wginfer_row["mean_ms"] > 0 else 0.0

        print(
            f"| {case['prompt_name']}/{case['max_new_tokens']} | {torch_row['input_tokens']} | "
            f"{torch_row['mean_new_tokens']:g} | {torch_row['mean_ms']:.2f} | {torch_row['tokens_per_sec']:.2f} | "
            f"{wginfer_row['mean_new_tokens']:g} | {wginfer_row['mean_ms']:.2f} | "
            f"{wginfer_row['tokens_per_sec']:.2f} | {speedup:.2f}x |"
        )

        torch_total_tokens += torch_row["mean_new_tokens"]
        wginfer_total_tokens += wginfer_row["mean_new_tokens"]
        torch_total_seconds += torch_row["mean_ms"] / 1000.0
        wginfer_total_seconds += wginfer_row["mean_ms"] / 1000.0

    torch_total_tok_s = torch_total_tokens / torch_total_seconds if torch_total_seconds > 0 else 0.0
    wginfer_total_tok_s = wginfer_total_tokens / wginfer_total_seconds if wginfer_total_seconds > 0 else 0.0
    overall_speedup = wginfer_total_tok_s / torch_total_tok_s if torch_total_tok_s > 0 else 0.0

    print("\n=== Throughput Summary ===")
    print(f"Torch total throughput   : {torch_total_tok_s:.2f} tok/s")
    print(f"wGInfer total throughput : {wginfer_total_tok_s:.2f} tok/s")
    print(f"Overall speedup          : {overall_speedup:.2f}x")


def build_result_payload(rows):
    return {"rows": rows}


def normalize_rows_for_json(rows):
    return {
        f"{prompt_name}::{max_new_tokens}": value
        for (prompt_name, max_new_tokens), value in rows.items()
    }


def parse_rows_from_json(rows):
    parsed = {}
    for key, value in rows.items():
        prompt_name, max_new_tokens = key.split("::", 1)
        parsed[(prompt_name, int(max_new_tokens))] = value
    return parsed


def run_backend_only(args, model_path):
    config = resolve_model_config(load_model_config(model_path))
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    prompts = random_inputs(tokenizer, config.text_config["vocab_size"], args.isl, args.warmup, args.repeat, args.seed)
    if args.backend_only == "torch":
        model = load_hf_model(model_path, args.device)
    else:
        model = wginfer.models.create_model(infer_model_type(config), model_path, wginfer_device(args.device))
    rows = benchmark_backend(args, tokenizer, model, prompts)
    print(RESULT_JSON_PREFIX + json.dumps(build_result_payload(normalize_rows_for_json(rows)), ensure_ascii=False))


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
    completed = subprocess.run(cmd, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} subprocess failed with exit code {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
        )

    lines = completed.stdout.splitlines()
    for line in reversed(lines):
        if line.startswith(RESULT_JSON_PREFIX):
            payload = json.loads(line[len(RESULT_JSON_PREFIX):])
            return parse_rows_from_json(payload["rows"])

    raise RuntimeError(
        f"Failed to parse {backend} subprocess result.\nstdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
    )


def main():
    parser = argparse.ArgumentParser(description="Benchmark Torch vs wGInfer inference throughput.")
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
        run_backend_only(args, model_path)
        return

    cases = [{"prompt_name": args.dataset, "max_new_tokens": osl} for osl in args.osl]

    torch_rows = run_backend_subprocess(args, "torch", model_path)
    wginfer_rows = run_backend_subprocess(args, "wginfer", model_path)

    print_report(cases, torch_rows, wginfer_rows)


if __name__ == "__main__":
    main()
