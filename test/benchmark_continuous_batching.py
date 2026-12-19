"""Multi-user concurrency benchmark for Qwen2 ContinuousBatchingEngine."""

from __future__ import annotations

import argparse
import random
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

from wginfer.core import DeviceType
from wginfer.engine import ContinuousBatchingEngine, EngineConfig, SamplingParams
from wginfer.models import create_model


def device_from_name(name: str) -> DeviceType:
    if name == "cpu":
        return DeviceType.CPU
    if name == "nvidia":
        return DeviceType.NVIDIA
    if name == "metax":
        return DeviceType.METAX
    raise ValueError(f"Unsupported device: {name}")


def query_gpu_state() -> str:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,pstate,clocks.mem,memory.used,memory.total,temperature.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return "unavailable"
        parts = [p.strip() for p in out.splitlines()[0].split(",")]
        if len(parts) == 6:
            return f"{parts[0]} | {parts[1]} @ {parts[2]} MHz | VRAM {parts[3]}/{parts[4]} MiB | {parts[5]}C"
        return out.splitlines()[0]
    except Exception:
        return "unavailable"


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = (len(ordered) - 1) * p / 100.0
    lo = int(idx)
    hi = min(len(ordered) - 1, lo + 1)
    frac = idx - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def make_prompts(count: int, length: int, voc: int, end_token: int, seed: int) -> list[list[int]]:
    hi = min(int(voc), 30000)
    lo = 100 if hi > 128 else 1
    rng = random.Random(seed)
    prompts: list[list[int]] = []
    for _ in range(count):
        seq: list[int] = []
        while len(seq) < length:
            tok = rng.randrange(lo, hi)
            if tok != int(end_token):
                seq.append(tok)
        prompts.append(seq)
    return prompts


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Qwen2 continuous batching throughput & latency")
    parser.add_argument("--model", required=True, type=str, help="Path to local Qwen2 model directory")
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--isl", default=256, type=int, help="Prompt token length per request")
    parser.add_argument("--osl", default=128, type=int, help="Generated token length per request")
    parser.add_argument("--concurrencies", nargs="+", type=int, default=[1, 2, 4, 8, 16, 32])
    parser.add_argument("--kv-page-size", default=16, type=int)
    parser.add_argument("--kv-pool-pages", default=2048, type=int)
    parser.add_argument("--max-batch-size", default=32, type=int)
    parser.add_argument("--max-num-batched-tokens", default=1024, type=int)
    parser.add_argument("--chunked-prefill-size", default=512, type=int)
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = device_from_name(args.device)
    print(f"GPU before load: {query_gpu_state()}")
    model = create_model(
        "qwen2",
        args.model,
        device,
        kv_page_size=args.kv_page_size,
        kv_pool_pages=args.kv_pool_pages,
    )
    pool_stats = model.model.kv_pool_stats()
    print(
        f"Loaded Qwen2 | pool={pool_stats['total_pages']} pages x {pool_stats['page_size']} tokens "
        f"({pool_stats['reserved_bytes'] / (1024 * 1024):.1f} MiB) | {query_gpu_state()}"
    )

    max_c = max(args.concurrencies)
    all_prompts = make_prompts(max_c, args.isl, model.meta.voc, model.meta.end_token, args.seed)
    cfg = EngineConfig(
        max_batch_size=args.max_batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        chunked_prefill_size=args.chunked_prefill_size,
        enable_chunked_prefill=True,
        kv_headroom_pages=2,
    )

    baseline_tok_s: float | None = None
    rows = []
    iso_len = min(32, args.osl)

    # Warmup + duplicate-prompt batch isolation check (verifies zero cross-request contamination).
    with ContinuousBatchingEngine(model, cfg) as engine:
        engine.generate_batch(
            [all_prompts[0]],
            [SamplingParams(max_new_tokens=8, top_k=1, top_p=1.0, temperature=1.0, ignore_eos=True)],
        )
        iso_sp = SamplingParams(max_new_tokens=iso_len, top_k=1, top_p=1.0, temperature=1.0, ignore_eos=True)
        iso = engine.generate_batch([all_prompts[0], all_prompts[0]], [iso_sp, iso_sp])
        if len(iso[0].generated_ids) != iso_len or iso[0].generated_ids != iso[1].generated_ids:
            first_diff = next(
                (i for i, (a, b) in enumerate(zip(iso[0].generated_ids, iso[1].generated_ids)) if a != b),
                -1,
            )
            raise AssertionError(
                f"Batch isolation mismatch on duplicate prompts (len={len(iso[0].generated_ids)} vs {len(iso[1].generated_ids)}, first_diff={first_diff})"
            )
        if 1 not in args.concurrencies:
            ref_res = engine.generate_batch(
                [all_prompts[0]],
                [SamplingParams(max_new_tokens=args.osl, top_k=1, top_p=1.0, temperature=1.0, ignore_eos=True)],
            )[0]
            baseline_tok_s = ref_res.completion_tokens / ref_res.total_time_s

    for c in args.concurrencies:
        with ContinuousBatchingEngine(model, cfg) as engine:
            prompts = all_prompts[:c]
            params = [
                SamplingParams(max_new_tokens=args.osl, top_k=1, top_p=1.0, temperature=1.0, ignore_eos=True)
            ] * c

            t0 = time.perf_counter()
            handles = [engine.submit(p, sp) for p, sp in zip(prompts, params)]
            results = [h.result() for h in handles]
            wall_s = time.perf_counter() - t0

            for idx, r in enumerate(results):
                if r.completion_tokens != args.osl or len(r.generated_ids) != args.osl or r.finish_reason != "length":
                    raise AssertionError(
                        f"Unexpected result at C={c} req#{idx}: completion_tokens={r.completion_tokens}, "
                        f"len={len(r.generated_ids)}, finish_reason={r.finish_reason}"
                    )

            st = engine.stats()
            kv = st["kv_pool"]
            if kv["free_pages"] != kv["total_pages"] or st["running"] != 0 or st["waiting"] != 0:
                raise AssertionError(
                    f"Resource leak at C={c}: free_pages={kv['free_pages']}/{kv['total_pages']}, "
                    f"running={st['running']}, waiting={st['waiting']}"
                )

            total_out = sum(r.completion_tokens for r in results)
            out_tok_s = total_out / wall_s
            if c == 1 or baseline_tok_s is None:
                baseline_tok_s = out_tok_s if c == 1 else baseline_tok_s
            speedup = out_tok_s / baseline_tok_s if baseline_tok_s else 1.0

            ttfts_ms = [r.ttft_s * 1000.0 for r in results]
            tpots_ms = [
                ((r.total_time_s - r.ttft_s) / max(1, r.completion_tokens - 1)) * 1000.0
                for r in results
            ]
            preemptions = st["total_preemptions"]
            steps = st["total_steps"]
            gpu_now = query_gpu_state()
            rows.append((
                c,
                out_tok_s,
                speedup,
                wall_s * 1000.0,
                sum(ttfts_ms) / len(ttfts_ms),
                percentile(ttfts_ms, 95),
                sum(tpots_ms) / len(tpots_ms),
                percentile(tpots_ms, 95),
                st["peak_batch_size"],
                preemptions,
                steps,
                gpu_now,
            ))

    print("\n| Concurrency | Output (tok/s) | Speedup vs C=1 | Wall (ms) | Mean TTFT (ms) | P95 TTFT (ms) | Mean TPOT (ms) | P95 TPOT (ms) | Peak BS | Preemptions |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for c, tps, spd, wall_ms, ttft_m, ttft_p95, tpot_m, tpot_p95, peak_bs, pre, _steps, _gpu in rows:
        print(
            f"| {c} | {tps:.2f} | {spd:.2f}x | {wall_ms:.1f} | {ttft_m:.1f} | {ttft_p95:.1f} | "
            f"{tpot_m:.2f} | {tpot_p95:.2f} | {peak_bs} | {pre} |"
        )
    print(
        f"\nBatch isolation ({iso_len} identical tokens for duplicate prompts) and zero KV page leaks "
        f"verified across concurrencies: {args.concurrencies}"
    )
    print(f"GPU after run: {rows[-1][-1] if rows else query_gpu_state()}")


if __name__ == "__main__":
    main()
