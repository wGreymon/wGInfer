"""Multi-user concurrency benchmark for Qwen2 ContinuousBatchingEngine (and SGLang comparison)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

RESULT_JSON_PREFIX = "BENCH_RESULT_JSON:"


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


def load_model_vocab_meta(model_path: str) -> tuple[int, int]:
    cfg_path = Path(os.path.expanduser(model_path)) / "config.json"
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    voc = int(cfg["vocab_size"])
    eos = cfg.get("eos_token_id", 0)
    if isinstance(eos, list):
        eos = eos[0] if eos else 0
    return voc, int(eos)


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


def print_single_engine_table(rows: list[dict[str, Any]]) -> None:
    print(
        "\n| Concurrency | Output (tok/s) | Speedup vs C=1 | Wall (ms) | Mean TTFT (ms) | "
        "P95 TTFT (ms) | Mean TPOT (ms) | P95 TPOT (ms) | Peak BS | Preemptions |"
    )
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(
            f"| {r['concurrency']} | {r['output_tok_s']:.2f} | {r['speedup']:.2f}x | {r['wall_ms']:.1f} | "
            f"{r['mean_ttft_ms']:.1f} | {r['p95_ttft_ms']:.1f} | {r['mean_tpot_ms']:.2f} | "
            f"{r['p95_tpot_ms']:.2f} | {r['peak_bs']} | {r['preemptions']} |"
        )


def print_comparison_table(wg_res: dict[str, Any], sg_res: dict[str, Any]) -> None:
    wg_by_c = {int(r["concurrency"]): r for r in wg_res["rows"]}
    sg_by_c = {int(r["concurrency"]): r for r in sg_res["rows"]}
    concurrencies = sorted(set(wg_by_c) | set(sg_by_c))

    print("\n=== Side-by-Side Comparison: wGInfer vs SGLang 0.5.23 ===")
    print(f"wGInfer GPU loaded: {wg_res['gpu_loaded']}")
    print(f"wGInfer GPU after:  {wg_res['gpu_after']}")
    print(f"SGLang  GPU loaded: {sg_res['gpu_loaded']}")
    print(f"SGLang  GPU after:  {sg_res['gpu_after']}")
    print(
        "\n| Concurrency | Engine | Output (tok/s) | Speedup vs C=1 | Wall (ms) | Mean TTFT (ms) | "
        "P95 TTFT (ms) | Mean TPOT (ms) | P95 TPOT (ms) | wGInfer vs SGLang |"
    )
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for c in concurrencies:
        wg = wg_by_c.get(c)
        sg = sg_by_c.get(c)
        if wg is not None:
            print(
                f"| **{c}** | **wGInfer** | **{wg['output_tok_s']:.2f}** | **{wg['speedup']:.2f}x** | "
                f"{wg['wall_ms']:.1f} | {wg['mean_ttft_ms']:.1f} | {wg['p95_ttft_ms']:.1f} | "
                f"{wg['mean_tpot_ms']:.2f} | {wg['p95_tpot_ms']:.2f} | — |"
            )
        if sg is not None:
            cmp_str = "—"
            if wg is not None and sg["output_tok_s"] > 0:
                ratio = wg["output_tok_s"] / sg["output_tok_s"]
                pct = (ratio - 1.0) * 100.0
                tpot_diff = wg["mean_tpot_ms"] - sg["mean_tpot_ms"]
                cmp_str = f"{ratio:.2f}x ({pct:+.1f}%), TPOT {tpot_diff:+.2f}ms"
            print(
                f"| {c} | SGLang 0.5.23 | {sg['output_tok_s']:.2f} | {sg['speedup']:.2f}x | "
                f"{sg['wall_ms']:.1f} | {sg['mean_ttft_ms']:.1f} | {sg['p95_ttft_ms']:.1f} | "
                f"{sg['mean_tpot_ms']:.2f} | {sg['p95_tpot_ms']:.2f} | {cmp_str} |"
            )


def run_wginfer(args: argparse.Namespace, all_prompts: list[list[int]]) -> dict[str, Any]:
    from wginfer.core import DeviceType
    from wginfer.engine import ContinuousBatchingEngine, EngineConfig, SamplingParams
    from wginfer.models import create_model

    if args.device == "cpu":
        device = DeviceType.CPU
    elif args.device == "nvidia":
        device = DeviceType.NVIDIA
    elif args.device == "metax":
        device = DeviceType.METAX
    else:
        raise ValueError(f"Unsupported device: {args.device}")

    gpu_before = query_gpu_state()
    print(f"GPU before load: {gpu_before}")
    model = create_model(
        "qwen2",
        os.path.expanduser(args.model),
        device,
        kv_page_size=args.kv_page_size,
        kv_pool_pages=args.kv_pool_pages,
    )
    pool_stats = model.model.kv_pool_stats()
    gpu_loaded = query_gpu_state()
    print(
        f"Loaded Qwen2 (wGInfer) | pool={pool_stats['total_pages']} pages x {pool_stats['page_size']} tokens "
        f"({pool_stats['reserved_bytes'] / (1024 * 1024):.1f} MiB) | {gpu_loaded}"
    )

    cfg = EngineConfig(
        max_batch_size=args.max_batch_size,
        max_num_batched_tokens=args.max_num_batched_tokens,
        chunked_prefill_size=args.chunked_prefill_size,
        enable_chunked_prefill=True,
        kv_headroom_pages=2,
    )

    baseline_tok_s: float | None = None
    rows: list[dict[str, Any]] = []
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
                f"Batch isolation mismatch on duplicate prompts "
                f"(len={len(iso[0].generated_ids)} vs {len(iso[1].generated_ids)}, first_diff={first_diff})"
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
            gpu_now = query_gpu_state()
            rows.append({
                "concurrency": c,
                "output_tok_s": out_tok_s,
                "speedup": speedup,
                "wall_ms": wall_s * 1000.0,
                "mean_ttft_ms": sum(ttfts_ms) / len(ttfts_ms),
                "p95_ttft_ms": percentile(ttfts_ms, 95),
                "mean_tpot_ms": sum(tpots_ms) / len(tpots_ms),
                "p95_tpot_ms": percentile(tpots_ms, 95),
                "peak_bs": st["peak_batch_size"],
                "preemptions": st["total_preemptions"],
                "steps": st["total_steps"],
                "gpu": gpu_now,
            })

    print_single_engine_table(rows)
    print(
        f"\nBatch isolation ({iso_len} identical tokens for duplicate prompts) and zero KV page leaks "
        f"verified across concurrencies: {args.concurrencies}"
    )
    gpu_after = rows[-1]["gpu"] if rows else query_gpu_state()
    print(f"GPU after run: {gpu_after}")
    return {
        "backend": "wginfer",
        "gpu_before": gpu_before,
        "gpu_loaded": gpu_loaded,
        "gpu_after": gpu_after,
        "rows": rows,
    }


def run_sglang(args: argparse.Namespace, all_prompts: list[list[int]]) -> dict[str, Any]:
    import sglang

    gpu_before = query_gpu_state()
    print(f"GPU before load: {gpu_before}")

    max_c = max(args.concurrencies)
    max_bs = max(args.max_batch_size, max_c)
    cg_max_bs = args.sglang_cuda_graph_max_bs if args.sglang_cuda_graph_max_bs > 0 else max_bs
    engine = sglang.Engine(
        model_path=os.path.expanduser(args.model),
        dtype="bfloat16",
        attention_backend="flashinfer",
        sampling_backend="flashinfer",
        mem_fraction_static=args.sglang_mem_fraction,
        max_running_requests=max_bs,
        chunked_prefill_size=args.chunked_prefill_size,
        max_prefill_tokens=args.max_num_batched_tokens,
        context_length=8192,
        cuda_graph_max_bs_decode=cg_max_bs,
        disable_cuda_graph=args.sglang_disable_cuda_graph,
        disable_radix_cache=True,
        stream_interval=1,
        trust_remote_code=True,
    )
    gpu_loaded = query_gpu_state()
    print(
        f"Loaded Qwen2 (SGLang) | max_bs={max_bs}, cg_max_bs={cg_max_bs}, "
        f"disable_cg={args.sglang_disable_cuda_graph}, mem_fraction={args.sglang_mem_fraction} | {gpu_loaded}"
    )

    async def run_one(prompt_ids: list[int], max_new_tokens: int) -> tuple[int, float, float]:
        req_t0 = time.perf_counter()
        first_tok_t: float | None = None
        comp_tokens = 0
        gen = await engine.async_generate(
            input_ids=prompt_ids,
            sampling_params={
                "max_new_tokens": max_new_tokens,
                "temperature": 0.0,
                "ignore_eos": True,
            },
            stream=True,
        )
        async for chunk in gen:
            now = time.perf_counter()
            meta = chunk.get("meta_info") or {}
            comp = int(meta.get("completion_tokens", comp_tokens))
            if comp > 0 and first_tok_t is None:
                first_tok_t = now
            comp_tokens = comp
        t_end = time.perf_counter()
        if first_tok_t is None:
            first_tok_t = t_end
        return comp_tokens, first_tok_t - req_t0, t_end - req_t0

    async def run_batch(prompts: list[list[int]], max_new_tokens: int) -> tuple[float, list[tuple[int, float, float]]]:
        t0 = time.perf_counter()
        results = await asyncio.gather(*(run_one(p, max_new_tokens) for p in prompts))
        wall_s = time.perf_counter() - t0
        return wall_s, list(results)

    baseline_tok_s: float | None = None
    rows: list[dict[str, Any]] = []
    try:
        # Warmup C=1 and C=min(4, max_c).
        engine.loop.run_until_complete(run_batch([all_prompts[0]], 8))
        warm_c = min(4, max_c)
        if warm_c > 1:
            engine.loop.run_until_complete(run_batch(all_prompts[:warm_c], 8))
        if 1 not in args.concurrencies:
            wall_s, res = engine.loop.run_until_complete(run_batch([all_prompts[0]], args.osl))
            baseline_tok_s = res[0][0] / wall_s

        for c in args.concurrencies:
            wall_s, results = engine.loop.run_until_complete(run_batch(all_prompts[:c], args.osl))
            for idx, (comp_tokens, _ttft_s, _total_s) in enumerate(results):
                if comp_tokens != args.osl:
                    raise AssertionError(
                        f"SGLang unexpected completion_tokens at C={c} req#{idx}: {comp_tokens} != {args.osl}"
                    )

            total_out = sum(r[0] for r in results)
            out_tok_s = total_out / wall_s
            if c == 1 or baseline_tok_s is None:
                baseline_tok_s = out_tok_s if c == 1 else baseline_tok_s
            speedup = out_tok_s / baseline_tok_s if baseline_tok_s else 1.0

            ttfts_ms = [r[1] * 1000.0 for r in results]
            tpots_ms = [
                ((r[2] - r[1]) / max(1, r[0] - 1)) * 1000.0
                for r in results
            ]
            gpu_now = query_gpu_state()
            rows.append({
                "concurrency": c,
                "output_tok_s": out_tok_s,
                "speedup": speedup,
                "wall_ms": wall_s * 1000.0,
                "mean_ttft_ms": sum(ttfts_ms) / len(ttfts_ms),
                "p95_ttft_ms": percentile(ttfts_ms, 95),
                "mean_tpot_ms": sum(tpots_ms) / len(tpots_ms),
                "p95_tpot_ms": percentile(tpots_ms, 95),
                "peak_bs": c,
                "preemptions": 0,
                "steps": 0,
                "gpu": gpu_now,
            })
    finally:
        engine.shutdown()

    print_single_engine_table(rows)
    gpu_after = rows[-1]["gpu"] if rows else query_gpu_state()
    print(f"GPU after run: {gpu_after}")
    return {
        "backend": "sglang",
        "gpu_before": gpu_before,
        "gpu_loaded": gpu_loaded,
        "gpu_after": gpu_after,
        "rows": rows,
    }


def run_backend_subprocess(args: argparse.Namespace, backend: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--backend",
        backend,
        "--emit-json",
        "--model",
        args.model,
        "--device",
        args.device,
        "--isl",
        str(args.isl),
        "--osl",
        str(args.osl),
        "--concurrencies",
        *(str(c) for c in args.concurrencies),
        "--kv-page-size",
        str(args.kv_page_size),
        "--kv-pool-pages",
        str(args.kv_pool_pages),
        "--max-batch-size",
        str(args.max_batch_size),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--chunked-prefill-size",
        str(args.chunked_prefill_size),
        "--seed",
        str(args.seed),
        "--sglang-mem-fraction",
        str(args.sglang_mem_fraction),
        "--sglang-cuda-graph-max-bs",
        str(args.sglang_cuda_graph_max_bs),
    ]
    if args.sglang_disable_cuda_graph:
        cmd.append("--sglang-disable-cuda-graph")

    env = os.environ.copy()
    if backend == "sglang":
        stubs_dir = Path(sys.executable).resolve().parents[1] / "lib" / "stubs"
        if stubs_dir.is_dir():
            cur_lib_path = env.get("LIBRARY_PATH", "")
            env["LIBRARY_PATH"] = f"{stubs_dir}:{cur_lib_path}" if cur_lib_path else str(stubs_dir)

    print(f"\n========== Running backend: {backend} ==========", flush=True)
    completed = subprocess.run(cmd, text=True, capture_output=True, env=env)
    json_line: str | None = None
    for line in completed.stdout.splitlines():
        if line.startswith(RESULT_JSON_PREFIX):
            json_line = line[len(RESULT_JSON_PREFIX) :]
        else:
            print(line)
    if completed.returncode != 0:
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"{backend} subprocess failed with exit code {completed.returncode}")
    if json_line is None:
        if completed.stderr:
            print(completed.stderr, file=sys.stderr)
        raise RuntimeError(f"Failed to parse {RESULT_JSON_PREFIX} output from {backend}")
    return json.loads(json_line)


def run_both(args: argparse.Namespace) -> None:
    wg_res = run_backend_subprocess(args, "wginfer")
    if args.cooldown > 0:
        print(f"\nGPU before cooldown: {query_gpu_state()}", flush=True)
        print(f"Cooling down for {args.cooldown}s...", flush=True)
        time.sleep(args.cooldown)
        print(f"GPU after cooldown:  {query_gpu_state()}", flush=True)
    sg_res = run_backend_subprocess(args, "sglang")
    print_comparison_table(wg_res, sg_res)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark Qwen2 continuous batching throughput & latency")
    parser.add_argument("--backend", default="wginfer", choices=["wginfer", "sglang", "both"], type=str)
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
    parser.add_argument("--cooldown", default=60, type=int, help="Cooldown seconds between backends in --backend both")
    parser.add_argument("--sglang-mem-fraction", default=0.72, type=float)
    parser.add_argument("--sglang-cuda-graph-max-bs", default=0, type=int)
    parser.add_argument("--sglang-disable-cuda-graph", action="store_true")
    parser.add_argument("--emit-json", action="store_true")
    parser.add_argument("--seed", default=42, type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.backend == "both":
        run_both(args)
        return

    voc, end_token = load_model_vocab_meta(args.model)
    max_c = max(args.concurrencies)
    all_prompts = make_prompts(max_c, args.isl, voc, end_token, args.seed)
    if args.backend == "wginfer":
        result = run_wginfer(args, all_prompts)
    else:
        result = run_sglang(args, all_prompts)

    if args.emit_json:
        print(f"{RESULT_JSON_PREFIX}{json.dumps(result)}", flush=True)


if __name__ == "__main__":
    main()
