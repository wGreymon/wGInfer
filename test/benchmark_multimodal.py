import argparse
import io
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import wginfer

if __package__:
    from .test_utils import torch_device, wginfer_device
else:
    TEST_DIR = Path(__file__).resolve().parent
    if str(TEST_DIR) not in sys.path:
        sys.path.insert(0, str(TEST_DIR))
    from test_utils import torch_device, wginfer_device

RESULT_JSON_PREFIX = "__RESULT_JSON__="
ALL_CASES = ("img_448x336", "img_1024x768", "multi_img_2", "video_8f")


def _make_structured_image(width: int, height: int) -> Image.Image:
    img = Image.new("RGB", (width, height), (245, 245, 245))
    draw = ImageDraw.Draw(img)
    draw.rectangle((width // 16, height // 12, width // 2, height // 2), fill=(215, 45, 45))
    draw.rectangle((width // 10, int(height * 0.58), int(width * 0.9), int(height * 0.72)), fill=(35, 165, 75))
    draw.ellipse((int(width * 0.62), int(height * 0.12), int(width * 0.92), int(height * 0.48)), fill=(40, 90, 215))
    return img


def _make_multi_images() -> tuple[Image.Image, Image.Image]:
    img1 = Image.new("RGB", (448, 336), (220, 35, 35))
    ImageDraw.Draw(img1).rectangle((0, 168, 448, 336), fill=(240, 215, 35))

    img2 = Image.new("RGB", (256, 384), (35, 85, 215))
    ImageDraw.Draw(img2).rectangle((128, 0, 256, 384), fill=(35, 175, 75))
    return img1, img2


def _make_video_frames(num_frames: int = 8, size: int = 224) -> np.ndarray:
    frames = np.full((num_frames, size, size, 3), 32, dtype=np.uint8)
    sq = 44
    y0 = (size - sq) // 2
    for idx in range(num_frames):
        x0 = 12 + int((size - sq - 24) * idx / max(num_frames - 1, 1))
        frames[idx, y0 : y0 + sq, x0 : x0 + sq] = (230, 35, 35)
    return frames


def build_workload(case_name: str) -> list[dict[str, Any]]:
    if case_name == "img_448x336":
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": _make_structured_image(448, 336)},
                    {"type": "text", "text": "Describe all shapes and colors in detail."},
                ],
            }
        ]
    if case_name == "img_1024x768":
        return [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": _make_structured_image(1024, 768)},
                    {"type": "text", "text": "Describe the layout and colored geometry in detail."},
                ],
            }
        ]
    if case_name == "multi_img_2":
        img1, img2 = _make_multi_images()
        return [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Image 1:"},
                    {"type": "image", "image": img1},
                    {"type": "text", "text": "Image 2:"},
                    {"type": "image", "image": img2},
                    {"type": "text", "text": "Compare both images carefully."},
                ],
            }
        ]
    if case_name == "video_8f":
        return [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": _make_video_frames(8, 224)},
                    {"type": "text", "text": "Describe the trajectory of the square across the frames."},
                ],
            }
        ]
    raise ValueError(f"Unsupported benchmark case: {case_name}")


def _sync(device_name: str) -> None:
    if device_name in {"nvidia", "metax"} and torch.cuda.is_available():
        torch.cuda.synchronize()


def _prepare_inputs(processor, messages: list[dict[str, Any]]) -> dict[str, Any]:
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=False,
    )


def _visual_token_count(inputs: dict[str, Any], merge_size: int = 2) -> int:
    total = 0
    for key in ("image_grid_thw", "video_grid_thw"):
        grid = inputs.get(key)
        if grid is not None:
            for t, h, w in grid.tolist():
                total += int(t) * (int(h) // merge_size) * (int(w) // merge_size)
    return total


class _TokenTimingStreamer:
    def __init__(self, on_token=None):
        self.expect_prompt = True
        self.token_times: list[float] = []
        self.on_token = on_token

    def put(self, token_ids):
        if self.expect_prompt:
            self.expect_prompt = False
            return
        now = time.perf_counter()
        self.token_times.extend([now] * token_ids.numel())
        if self.on_token is not None:
            self.on_token(len(self.token_times))

    def end(self):
        pass


def _query_gpu_state(device_name: str) -> dict[str, str] | None:
    if device_name != "nvidia":
        return None
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=pstate,clocks.mem,temperature.gpu,power.draw,memory.used",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
    except Exception:
        return None
    lines = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not lines:
        return None
    parts = [part.strip() for part in lines[0].split(",")]
    if len(parts) < 5:
        return None
    return {
        "pstate": parts[0],
        "mem_clock": parts[1],
        "temp_c": parts[2],
        "power_w": parts[3],
        "mem_used": parts[4],
    }


def _record_trial(
    token_times: list[float],
    gen_tokens: int,
    t0: float,
    t_end: float,
    args,
    **extras: float,
) -> dict[str, Any]:
    if args.ignore_eos and gen_tokens != args.osl:
        raise RuntimeError(f"Generated {gen_tokens} tokens, expected {args.osl}")
    if not token_times:
        raise RuntimeError("No output token timestamps recorded")
    ttft_s = token_times[0] - t0
    e2e_s = t_end - t0
    tpot_ms = ((e2e_s - ttft_s) / (len(token_times) - 1)) * 1000.0 if len(token_times) > 1 else 0.0
    trial: dict[str, Any] = {
        "gen_tokens": float(gen_tokens),
        "ttft_ms": ttft_s * 1000.0,
        "tpot_ms": tpot_ms,
        "e2e_ms": e2e_s * 1000.0,
        "itls_s": [t1 - t0_i for t0_i, t1 in zip(token_times, token_times[1:])],
    }
    trial.update(extras)
    return trial


def _summarize_trials(
    trials: list[dict[str, Any]],
    prompt_tokens: int,
    visual_tokens: int,
) -> dict[str, float]:
    all_itls = [dt for t in trials for dt in t.get("itls_s", ())]
    out: dict[str, float] = {
        "prompt_tokens": float(prompt_tokens),
        "visual_tokens": float(visual_tokens),
        "gen_tokens": statistics.mean(t["gen_tokens"] for t in trials),
        "ttft_ms": statistics.mean(t["ttft_ms"] for t in trials),
        "tpot_ms": statistics.mean(t["tpot_ms"] for t in trials),
        "p99_itl_ms": float(np.percentile(all_itls, 99) * 1000.0) if all_itls else 0.0,
        "e2e_ms": statistics.mean(t["e2e_ms"] for t in trials),
    }
    out["decode_tok_s"] = 1000.0 / out["tpot_ms"] if out["tpot_ms"] > 0 else 0.0
    out["output_tok_s"] = out["gen_tokens"] / (out["e2e_ms"] / 1000.0) if out["e2e_ms"] > 0 else 0.0
    for extra in ("prep_ms", "vision_ms", "scatter_ms", "prefill_ms"):
        if extra in trials[0]:
            out[extra] = statistics.mean(t[extra] for t in trials)
    return out


def _warmup_sample_idx(args) -> int:
    return args.warmup - 1 if args.warmup > 0 else 0


def _sample_gpu_state_for_idx(args, idx: int, current_state: dict[str, str] | None) -> dict[str, str] | None:
    if current_state is not None:
        return current_state
    if idx == _warmup_sample_idx(args):
        return _query_gpu_state(args.device)
    return None


def run_wginfer_bench(args) -> dict[str, Any]:
    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = wginfer.models.create_model("qwen3_5", model_path, wginfer_device(args.device))
    model.load_weights()

    results = {}
    gpu_states: dict[str, dict[str, str] | None] = {}
    for case_name in args.cases:
        messages = build_workload(case_name)
        ref_inputs = _prepare_inputs(processor, messages)
        prompt_tokens = int(ref_inputs["input_ids"].shape[1])
        visual_tokens = _visual_token_count(ref_inputs)

        trials = []
        gpu_state = None
        sample_idx = _warmup_sample_idx(args)
        half_step = max(1, args.osl // 2)
        for idx in range(args.warmup + args.repeat):
            timings: dict[str, Any] = {}
            token_times: list[float] = []
            gen_ids: list[int] = []
            _sync(args.device)
            t0 = time.perf_counter()
            if args.include_preprocess:
                inputs = _prepare_inputs(processor, messages)
                prep_ms = (time.perf_counter() - t0) * 1000.0
            else:
                inputs = ref_inputs
                prep_ms = 0.0
            for tok in model.generate_multimodal_stream(
                inputs["input_ids"],
                pixel_values=inputs.get("pixel_values"),
                image_grid_thw=inputs.get("image_grid_thw"),
                pixel_values_videos=inputs.get("pixel_values_videos"),
                video_grid_thw=inputs.get("video_grid_thw"),
                mm_token_type_ids=inputs.get("mm_token_type_ids"),
                max_new_tokens=args.osl,
                top_k=1,
                top_p=1.0,
                temperature=1.0,
                ignore_eos=args.ignore_eos,
                timings=timings,
            ):
                token_times.append(time.perf_counter())
                gen_ids.append(int(tok))
                if idx == sample_idx and gpu_state is None and len(token_times) == half_step:
                    gpu_state = _query_gpu_state(args.device)
            _sync(args.device)
            t_end = time.perf_counter()
            gpu_state = _sample_gpu_state_for_idx(args, idx, gpu_state)
            if idx >= args.warmup:
                extras = {
                    "vision_ms": float(timings.get("vision_ms", 0.0)),
                    "scatter_ms": float(timings.get("scatter_ms", 0.0)),
                    "prefill_ms": float(timings.get("prefill_ms", 0.0)),
                }
                if args.include_preprocess:
                    extras["prep_ms"] = prep_ms
                trials.append(_record_trial(token_times, len(gen_ids), t0, t_end, args, **extras))
        results[case_name] = _summarize_trials(trials, prompt_tokens, visual_tokens)
        gpu_states[case_name] = gpu_state
    return {"backend": "wginfer", "gpu_states": gpu_states, "cases": results}


def run_hf_bench(args) -> dict[str, Any]:
    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    dev = torch_device(args.device)
    try:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.bfloat16, trust_remote_code=True
        )
    except TypeError:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, trust_remote_code=True
        )
    model = model.to(dev).eval()
    stop_options = {"eos_token_id": None} if args.ignore_eos else {}
    pad_id = processor.tokenizer.eos_token_id

    results = {}
    gpu_states: dict[str, dict[str, str] | None] = {}
    for case_name in args.cases:
        messages = build_workload(case_name)
        ref_inputs = _prepare_inputs(processor, messages)
        prompt_tokens = int(ref_inputs["input_ids"].shape[1])
        visual_tokens = _visual_token_count(ref_inputs)
        ref_model_inputs = {
            k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in ref_inputs.items()
        }

        trials = []
        gpu_state = None
        sample_idx = _warmup_sample_idx(args)
        half_step = max(1, args.osl // 2)

        def _maybe_sample_hf(n_tokens: int) -> None:
            nonlocal gpu_state
            if gpu_state is None and n_tokens >= half_step:
                gpu_state = _query_gpu_state(args.device)

        for idx in range(args.warmup + args.repeat):
            streamer = _TokenTimingStreamer(on_token=_maybe_sample_hf if idx == sample_idx else None)
            _sync(args.device)
            t0 = time.perf_counter()
            if args.include_preprocess:
                cur_inputs = _prepare_inputs(processor, messages)
                model_inputs = {
                    k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in cur_inputs.items()
                }
                _sync(args.device)
                prep_ms = (time.perf_counter() - t0) * 1000.0
            else:
                model_inputs = ref_model_inputs
                prep_ms = 0.0
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=args.osl,
                    do_sample=False,
                    pad_token_id=pad_id,
                    streamer=streamer,
                    **stop_options,
                )
            _sync(args.device)
            t_end = time.perf_counter()
            gpu_state = _sample_gpu_state_for_idx(args, idx, gpu_state)
            gen_len = int(outputs.shape[-1]) - prompt_tokens
            if idx >= args.warmup:
                extras = {"prep_ms": prep_ms} if args.include_preprocess else {}
                trials.append(_record_trial(streamer.token_times, gen_len, t0, t_end, args, **extras))
        results[case_name] = _summarize_trials(trials, prompt_tokens, visual_tokens)
        gpu_states[case_name] = gpu_state
    return {"backend": "hf", "gpu_states": gpu_states, "cases": results}


def run_sglang_bench(args) -> dict[str, Any]:
    import sglang

    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    engine = sglang.Engine(
        model_path=model_path,
        dtype="bfloat16",
        attention_backend="flashinfer",
        sampling_backend="flashinfer",
        mem_fraction_static=args.sglang_mem_fraction,
        max_running_requests=1,
        context_length=8192,
        cuda_graph_max_bs_decode=1,
        disable_radix_cache=True,
        stream_interval=1,
        trust_remote_code=True,
    )

    results = {}
    gpu_states: dict[str, dict[str, str] | None] = {}
    try:
        for case_name in args.cases:
            messages = build_workload(case_name)
            ref_inputs = _prepare_inputs(processor, messages)
            expected_prompt_tokens = int(ref_inputs["input_ids"].shape[1])
            expected_visual_tokens = _visual_token_count(ref_inputs)
            prompt_text = processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            content = messages[0]["content"]
            images = [part["image"] for part in content if part.get("type") == "image"]
            videos = [part["video"] for part in content if part.get("type") == "video"]
            image_data = images[0] if len(images) == 1 else (images if images else None)
            video_data = videos[0] if len(videos) == 1 else (videos if videos else None)

            trials = []
            gpu_state = None
            sample_idx = _warmup_sample_idx(args)
            half_step = max(1, args.osl // 2)
            observed_prompt_tokens = expected_prompt_tokens
            for idx in range(args.warmup + args.repeat):
                token_times: list[float] = []
                prev_comp = 0
                prev_t = time.perf_counter()
                last_meta: dict[str, Any] = {}
                _sync(args.device)
                t0 = time.perf_counter()
                prev_t = t0
                for chunk in engine.generate(
                    prompt=prompt_text,
                    image_data=image_data,
                    video_data=video_data,
                    sampling_params={
                        "max_new_tokens": args.osl,
                        "temperature": 0.0,
                        "ignore_eos": args.ignore_eos,
                    },
                    stream=True,
                ):
                    now = time.perf_counter()
                    meta = chunk.get("meta_info") or {}
                    last_meta = meta
                    comp = int(meta.get("completion_tokens", prev_comp))
                    if comp > prev_comp:
                        delta = comp - prev_comp
                        step_dt = (now - prev_t) / delta
                        for step in range(delta):
                            token_times.append(prev_t + step_dt * (step + 1))
                        prev_comp = comp
                        if idx == sample_idx and gpu_state is None and prev_comp >= half_step:
                            gpu_state = _query_gpu_state(args.device)
                    prev_t = now
                t_end = time.perf_counter()
                gpu_state = _sample_gpu_state_for_idx(args, idx, gpu_state)
                observed_prompt_tokens = int(last_meta.get("prompt_tokens", expected_prompt_tokens))
                if idx >= args.warmup:
                    trials.append(_record_trial(token_times, prev_comp, t0, t_end, args))
            summary = _summarize_trials(trials, observed_prompt_tokens, expected_visual_tokens)
            summary["expected_prompt_tokens"] = float(expected_prompt_tokens)
            summary["sglang_prompt_tokens"] = float(observed_prompt_tokens)
            results[case_name] = summary
            gpu_states[case_name] = gpu_state
    finally:
        engine.shutdown()
    return {"backend": "sglang", "gpu_states": gpu_states, "cases": results}


def run_backend_subprocess(args, backend: str) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--backend-only",
        backend,
        "--model",
        args.model,
        "--device",
        args.device,
        "--osl",
        str(args.osl),
        "--warmup",
        str(args.warmup),
        "--repeat",
        str(args.repeat),
        "--cases",
        *args.cases,
    ]
    if not args.ignore_eos:
        cmd.append("--allow-eos")
    if args.include_preprocess:
        cmd.append("--include-preprocess")
    if backend == "sglang":
        cmd.extend(["--sglang-mem-fraction", str(args.sglang_mem_fraction)])
    completed = subprocess.run(cmd, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} subprocess failed with exit code {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
        )
    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_JSON_PREFIX):
            return json.loads(line[len(RESULT_JSON_PREFIX) :])
    raise RuntimeError(
        f"Failed to parse {backend} subprocess output.\nstdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
    )


def print_report(args, wg_res: dict[str, Any], hf_res: dict[str, Any] | None) -> None:
    print(f"\n=== Qwen3.5 Multimodal Performance Benchmark (device={args.device}, OSL={args.osl}, repeat={args.repeat}) ===")
    header = (
        f"{'Case':<13} | {'Vis/Tot':>8} | {'ViT(ms)':>7} | {'Prefill':>7} | "
        f"{'WG TTFT':>8} | {'HF TTFT':>8} | {'TTFT Spd':>8} | "
        f"{'WG TPOT':>8} | {'HF TPOT':>8} | {'WG E2E':>9} | {'HF E2E':>9} | {'E2E Spd':>7}"
    )
    print(header)
    print("-" * len(header))
    for name in args.cases:
        wg = wg_res["cases"][name]
        vis_tot = f"{int(wg['visual_tokens'])}/{int(wg['prompt_tokens'])}"
        if hf_res is not None:
            hf = hf_res["cases"][name]
            ttft_spd = hf["ttft_ms"] / wg["ttft_ms"] if wg["ttft_ms"] > 0 else 0.0
            e2e_spd = hf["e2e_ms"] / wg["e2e_ms"] if wg["e2e_ms"] > 0 else 0.0
            print(
                f"{name:<13} | {vis_tot:>8} | {wg['vision_ms']:>7.2f} | {wg['prefill_ms']:>7.2f} | "
                f"{wg['ttft_ms']:>8.2f} | {hf['ttft_ms']:>8.2f} | {ttft_spd:>7.2f}x | "
                f"{wg['tpot_ms']:>8.2f} | {hf['tpot_ms']:>8.2f} | {wg['e2e_ms']:>9.2f} | {hf['e2e_ms']:>9.2f} | {e2e_spd:>6.2f}x"
            )
        else:
            print(
                f"{name:<13} | {vis_tot:>8} | {wg['vision_ms']:>7.2f} | {wg['prefill_ms']:>7.2f} | "
                f"{wg['ttft_ms']:>8.2f} | {'—':>8} | {'—':>8} | "
                f"{wg['tpot_ms']:>8.2f} | {'—':>8} | {wg['e2e_ms']:>9.2f} | {'—':>9} | {'—':>7}"
            )


def parse_args():
    parser = argparse.ArgumentParser(description="Benchmark Qwen3.5 multimodal performance (wGInfer vs HF Transformers vs SGLang)")
    parser.add_argument("--model", default="/home/wgreymon/models/Qwen3.5-2B", type=str)
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--cases", nargs="+", choices=list(ALL_CASES), default=list(ALL_CASES))
    parser.add_argument("--osl", default=128, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--repeat", default=3, type=int)
    parser.add_argument("--ignore-eos", dest="ignore_eos", action="store_true", default=True)
    parser.add_argument("--allow-eos", dest="ignore_eos", action="store_false")
    parser.add_argument("--include-preprocess", action="store_true", default=False)
    parser.add_argument("--sglang-mem-fraction", default=0.72, type=float)
    parser.add_argument("--skip-hf", action="store_true", default=False)
    parser.add_argument("--backend-only", choices=["wginfer", "hf", "sglang"], default=None)
    parser.add_argument("--output", default=None, type=str)
    return parser.parse_args()


def _write_output(args, payload: dict[str, Any]) -> None:
    if args.output is None:
        return
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def main():
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    args = parse_args()
    if args.backend_only is not None:
        runners = {
            "wginfer": run_wginfer_bench,
            "hf": run_hf_bench,
            "sglang": run_sglang_bench,
        }
        payload = runners[args.backend_only](args)
        _write_output(args, payload)
        print(RESULT_JSON_PREFIX + json.dumps(payload, ensure_ascii=False))
        return

    hf_res = None if args.skip_hf else run_backend_subprocess(args, "hf")
    wg_res = run_backend_subprocess(args, "wginfer")
    print_report(args, wg_res, hf_res)
    _write_output(args, {"args": vars(args), "wginfer": wg_res, "hf": hf_res})


if __name__ == "__main__":
    main()
