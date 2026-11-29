import argparse
import io
import json
import logging
import os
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

from test_utils import torch_device, wginfer_device

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

RESULT_JSON_PREFIX = "__RESULT_JSON__="

PROMPTS = {
    "short": "Who are you?",
    "medium": (
        "Explain the role of KV cache in transformer decoding, and give a short "
        "step-by-step example with one prompt token and two generated tokens."
    ),
    "long": (
        "I am building a tiny LLM inference system from scratch. Please provide a "
        "concise engineering checklist that covers model loading, tensor layout, "
        "runtime abstraction, memory reuse, operator profiling, and end-to-end "
        "benchmarking. Keep the answer practical and implementation-oriented."
    ),
}

logging.getLogger("transformers.dynamic_module_utils").setLevel(logging.ERROR)


def is_gpu_device(device_name):
    return device_name in {"nvidia", "metax"}


def parse_csv(text, caster=str):
    return [caster(x.strip()) for x in text.split(",") if x.strip()]


def resolve_model_path(model_path):
    model_id = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
    if model_path:
        model_path = os.path.expanduser(model_path)
    if model_path and os.path.isdir(model_path):
        print(f"Loading model from local path: {model_path}")
        return model_path
    print(f"Loading model from Hugging Face: {model_id}")
    return snapshot_download(model_id)


def load_hf_model(model_path, device_name):
    model_path = resolve_model_path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, trust_remote_code=True)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_path, torch_dtype=torch.bfloat16, trust_remote_code=True)
    return tokenizer, model.to(torch_device(device_name)).eval()


def load_wginfer_model(model_path, device_name, model_type):
    return wginfer.models.create_model(model_type, model_path, wginfer_device(device_name))


def load_tokenizer_only(model_path):
    model_path = resolve_model_path(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    return tokenizer, model_path


def sync_torch(device_name):
    if is_gpu_device(device_name):
        torch.cuda.synchronize()


def sync_wginfer(device_name):
    RuntimeAPI(wginfer_device(device_name)).device_synchronize()


def build_input_ids(tokenizer, prompt, input_tokens=None):
    text = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    if input_tokens is None:
        return tokenizer.encode(text)

    # Keep the chat template and generation marker, sizing only the user content.
    prefix, suffix = text.split(prompt, 1)
    prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
    suffix_ids = tokenizer.encode(suffix, add_special_tokens=False)
    template_tokens = len(prefix_ids) + len(suffix_ids)
    if input_tokens < template_tokens:
        raise ValueError(f"--isl must be at least {template_tokens} for this chat template")
    content = tokenizer.encode(prompt + "\n", add_special_tokens=False)
    copies, tail = divmod(input_tokens - template_tokens, len(content))
    return prefix_ids + content * copies + content[:tail] + suffix_ids


def build_cases(tokenizer, prompt_names, max_new_tokens_list, input_tokens=None):
    prompts = {name: build_input_ids(tokenizer, PROMPTS[name], input_tokens) for name in prompt_names}
    return [
        {
            "prompt_name": prompt_name,
            "max_new_tokens": max_new_tokens,
            "input_ids": prompts[prompt_name],
        }
        for prompt_name in prompt_names
        for max_new_tokens in max_new_tokens_list
    ]


def build_case_order(prompt_names, max_new_tokens_list):
    return [
        {
            "prompt_name": prompt_name,
            "max_new_tokens": max_new_tokens,
        }
        for prompt_name in prompt_names
        for max_new_tokens in max_new_tokens_list
    ]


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


def benchmark_backend(backend, tokenizer, model, cases, warmup, repeat, top_k, top_p, temperature, device_name,
                      ignore_eos=False):
    run_case = partial(run_torch_case, tokenizer, model) if backend == "torch" else partial(run_wginfer_case, model)
    rows = {}
    for case in cases:
        latencies = []
        generated = []
        for trial in range(warmup + repeat):
            elapsed, new_tokens = run_case(
                case["input_ids"], case["max_new_tokens"], top_k, top_p, temperature, device_name, ignore_eos
            )
            if ignore_eos and new_tokens != case["max_new_tokens"]:
                raise RuntimeError(f"{backend} returned {new_tokens} tokens, expected {case['max_new_tokens']}")
            if trial >= warmup:
                latencies.append(elapsed)
                generated.append(new_tokens)

        mean_s = statistics.mean(latencies)
        rows[(case["prompt_name"], case["max_new_tokens"])] = {
            "input_tokens": len(case["input_ids"]),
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


def run_backend_only(args):
    prompt_names = parse_csv(args.prompts)
    max_new_tokens_list = parse_csv(args.osl, int)

    for name in prompt_names:
        if name not in PROMPTS:
            raise ValueError(f"Unknown prompt preset: {name}. Valid keys: {list(PROMPTS.keys())}")

    if args.backend_only == "torch":
        tokenizer, model = load_hf_model(args.model, args.device)
    elif args.backend_only == "wginfer":
        tokenizer, model_path = load_tokenizer_only(args.model)
        model = load_wginfer_model(model_path, args.device, args.model_type)
    else:
        raise ValueError(f"Unknown backend_only value: {args.backend_only}")

    cases = build_cases(tokenizer, prompt_names, max_new_tokens_list, args.isl)
    rows = benchmark_backend(
        args.backend_only, tokenizer, model, cases, args.warmup, args.repeat,
        args.top_k, args.top_p, args.temperature, args.device, args.ignore_eos,
    )
    print(RESULT_JSON_PREFIX + json.dumps(build_result_payload(normalize_rows_for_json(rows)), ensure_ascii=False))


def run_backend_subprocess(args, backend, model_path):
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--backend-only",
        backend,
        "--model-type",
        args.model_type,
        "--device",
        args.device,
        "--prompts",
        args.prompts,
        "--osl",
        args.osl,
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
    if args.isl is not None:
        cmd.extend(["--isl", str(args.isl)])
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
    parser.add_argument("--model-type", default="qwen2", choices=wginfer.models.supported_model_types(), type=str)
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--prompts", default="short,medium,long", type=str)
    parser.add_argument("--isl", "--input-tokens", type=int,
                        help="Input sequence length in tokens, including the chat template")
    parser.add_argument("--osl", "--max-new-tokens", default="32,64,128",
                        help="Output sequence lengths in tokens (comma-separated budgets, exact with --ignore-eos)")
    parser.add_argument("--ignore-eos", action="store_true", help="Generate the full output budget on both backends")
    parser.add_argument("--warmup", default=2, type=int)
    parser.add_argument("--repeat", default=3, type=int)
    parser.add_argument("--top-k", default=1, type=int)
    parser.add_argument("--top-p", default=1.0, type=float)
    parser.add_argument("--temperature", default=1.0, type=float)
    parser.add_argument("--backend-only", choices=["torch", "wginfer"], default=None)
    args = parser.parse_args()
    if args.isl is not None and args.isl < 1:
        parser.error("--isl must be positive")

    if args.backend_only is not None:
        run_backend_only(args)
        return

    model_path = resolve_model_path(args.model)
    prompt_names = parse_csv(args.prompts)
    max_new_tokens_list = parse_csv(args.osl, int)
    for name in prompt_names:
        if name not in PROMPTS:
            raise ValueError(f"Unknown prompt preset: {name}. Valid keys: {list(PROMPTS.keys())}")
    cases = build_case_order(prompt_names, max_new_tokens_list)

    torch_rows = run_backend_subprocess(args, "torch", model_path)
    wginfer_rows = run_backend_subprocess(args, "wginfer", model_path)

    print_report(cases, torch_rows, wginfer_rows)


if __name__ == "__main__":
    main()
