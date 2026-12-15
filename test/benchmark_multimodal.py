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
    def __init__(self):
        self.expect_prompt = True
        self.token_times: list[float] = []

    def put(self, token_ids):
        if self.expect_prompt:
            self.expect_prompt = False
            return
        now = time.perf_counter()
        self.token_times.extend([now] * token_ids.numel())

    def end(self):
        pass


def _summarize_trials(trials: list[dict[str, float]], prompt_tokens: int, visual_tokens: int) -> dict[str, float]:
    out: dict[str, float] = {
        "prompt_tokens": float(prompt_tokens),
        "visual_tokens": float(visual_tokens),
        "gen_tokens": statistics.mean(t["gen_tokens"] for t in trials),
        "ttft_ms": statistics.mean(t["ttft_ms"] for t in trials),
        "tpot_ms": statistics.mean(t["tpot_ms"] for t in trials),
        "e2e_ms": statistics.mean(t["e2e_ms"] for t in trials),
    }
    out["decode_tok_s"] = 1000.0 / out["tpot_ms"] if out["tpot_ms"] > 0 else 0.0
    out["output_tok_s"] = out["gen_tokens"] / (out["e2e_ms"] / 1000.0) if out["e2e_ms"] > 0 else 0.0
    for extra in ("vision_ms", "scatter_ms", "prefill_ms"):
        if extra in trials[0]:
            out[extra] = statistics.mean(t[extra] for t in trials)
    return out


def run_wginfer_bench(args) -> dict[str, Any]:
    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = wginfer.models.create_model("qwen3_5", model_path, wginfer_device(args.device))
    model.load_weights()

    results = {}
    for case_name in args.cases:
        inputs = _prepare_inputs(processor, build_workload(case_name))
        prompt_tokens = int(inputs["input_ids"].shape[1])
        visual_tokens = _visual_token_count(inputs)

        trials = []
        for idx in range(args.warmup + args.repeat):
            timings: dict[str, Any] = {}
            token_times: list[float] = []
            gen_ids: list[int] = []
            _sync(args.device)
            t0 = time.perf_counter()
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
            _sync(args.device)
            t_end = time.perf_counter()
            if args.ignore_eos and len(gen_ids) != args.osl:
                raise RuntimeError(f"wginfer generated {len(gen_ids)} tokens, expected {args.osl}")
            if idx >= args.warmup:
                ttft_s = token_times[0] - t0
                e2e_s = t_end - t0
                tpot_ms = ((e2e_s - ttft_s) / (len(token_times) - 1)) * 1000.0 if len(token_times) > 1 else 0.0
                trials.append(
                    {
                        "gen_tokens": float(len(gen_ids)),
                        "vision_ms": float(timings.get("vision_ms", 0.0)),
                        "scatter_ms": float(timings.get("scatter_ms", 0.0)),
                        "prefill_ms": float(timings.get("prefill_ms", 0.0)),
                        "ttft_ms": ttft_s * 1000.0,
                        "tpot_ms": tpot_ms,
                        "e2e_ms": e2e_s * 1000.0,
                    }
                )
        results[case_name] = _summarize_trials(trials, prompt_tokens, visual_tokens)
    return {"backend": "wginfer", "cases": results}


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
    for case_name in args.cases:
        inputs = _prepare_inputs(processor, build_workload(case_name))
        prompt_tokens = int(inputs["input_ids"].shape[1])
        visual_tokens = _visual_token_count(inputs)
        model_inputs = {
            k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }

        trials = []
        for idx in range(args.warmup + args.repeat):
            streamer = _TokenTimingStreamer()
            _sync(args.device)
            t0 = time.perf_counter()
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
            gen_len = int(outputs.shape[-1]) - prompt_tokens
            if args.ignore_eos and gen_len != args.osl:
                raise RuntimeError(f"hf generated {gen_len} tokens, expected {args.osl}")
            if idx >= args.warmup:
                ttft_s = streamer.token_times[0] - t0
                e2e_s = t_end - t0
                tpot_ms = ((e2e_s - ttft_s) / (gen_len - 1)) * 1000.0 if gen_len > 1 else 0.0
                trials.append(
                    {
                        "gen_tokens": float(gen_len),
                        "ttft_ms": ttft_s * 1000.0,
                        "tpot_ms": tpot_ms,
                        "e2e_ms": e2e_s * 1000.0,
                    }
                )
        results[case_name] = _summarize_trials(trials, prompt_tokens, visual_tokens)
    return {"backend": "hf", "cases": results}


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
    parser = argparse.ArgumentParser(description="Benchmark Qwen3.5 multimodal performance (wGInfer vs HF Transformers)")
    parser.add_argument("--model", default="/home/wgreymon/models/Qwen3.5-2B", type=str)
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument("--cases", nargs="+", choices=list(ALL_CASES), default=list(ALL_CASES))
    parser.add_argument("--osl", default=128, type=int)
    parser.add_argument("--warmup", default=1, type=int)
    parser.add_argument("--repeat", default=3, type=int)
    parser.add_argument("--ignore-eos", dest="ignore_eos", action="store_true", default=True)
    parser.add_argument("--allow-eos", dest="ignore_eos", action="store_false")
    parser.add_argument("--skip-hf", action="store_true", default=False)
    parser.add_argument("--backend-only", choices=["wginfer", "hf"], default=None)
    parser.add_argument("--output", default=None, type=str)
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    args = parse_args()
    if args.backend_only == "wginfer":
        print(RESULT_JSON_PREFIX + json.dumps(run_wginfer_bench(args), ensure_ascii=False))
        return
    if args.backend_only == "hf":
        print(RESULT_JSON_PREFIX + json.dumps(run_hf_bench(args), ensure_ascii=False))
        return

    hf_res = None if args.skip_hf else run_backend_subprocess(args, "hf")
    wg_res = run_backend_subprocess(args, "wginfer")
    print_report(args, wg_res, hf_res)

    if args.output is not None:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"args": vars(args), "wginfer": wg_res, "hf": hf_res}, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
