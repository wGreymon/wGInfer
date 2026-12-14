import argparse
import io
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_SRC = REPO_ROOT / "python"
if str(PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(PYTHON_SRC))

import wginfer
from wginfer.models.qwen3_5 import compute_qwen3_5_rope_index

if __package__:
    from .test_utils import torch_device, wginfer_device
else:
    TEST_DIR = Path(__file__).resolve().parent
    if str(TEST_DIR) not in sys.path:
        sys.path.insert(0, str(TEST_DIR))
    from test_utils import torch_device, wginfer_device

RESULT_JSON_PREFIX = "__RESULT_JSON__="


def _make_single_image() -> Image.Image:
    img = Image.new("RGB", (448, 336), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle((20, 20, 180, 140), fill=(220, 30, 30))
    draw.rectangle((40, 180, 408, 225), fill=(30, 180, 70))
    draw.ellipse((290, 230, 410, 325), fill=(30, 80, 220))
    return img


def _make_multi_images() -> tuple[Image.Image, Image.Image]:
    img1 = Image.new("RGB", (448, 336), (220, 30, 30))
    draw1 = ImageDraw.Draw(img1)
    draw1.rectangle((0, 168, 448, 336), fill=(245, 220, 30))

    img2 = Image.new("RGB", (256, 384), (30, 80, 220))
    draw2 = ImageDraw.Draw(img2)
    draw2.rectangle((128, 0, 256, 384), fill=(30, 180, 70))
    return img1, img2


def _make_synthetic_video() -> np.ndarray:
    frames = np.full((4, 224, 224, 3), 30, dtype=np.uint8)
    for idx, x in enumerate((16, 64, 112, 160)):
        frames[idx, 88:136, x : x + 48] = (230, 30, 30)
    return frames


def build_cases(args) -> list[tuple[str, list[dict]]]:
    if args.image:
        content: list[dict] = []
        for path in args.image:
            resolved = os.path.expanduser(path)
            content.append({"type": "image", "image": Image.open(resolved).convert("RGB")})
        content.append({"type": "text", "text": args.prompt})
        return [("custom_image", [{"role": "user", "content": content}])]

    cases: list[tuple[str, list[dict]]] = []
    for name in args.cases:
        if name == "single_image":
            cases.append(
                (
                    "single_image",
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": _make_single_image()},
                                {
                                    "type": "text",
                                    "text": "Describe the colored shapes and their positions in this image briefly.",
                                },
                            ],
                        }
                    ],
                )
            )
        elif name == "multi_image":
            img1, img2 = _make_multi_images()
            cases.append(
                (
                    "multi_image",
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": "Image 1:"},
                                {"type": "image", "image": img1},
                                {"type": "text", "text": "Image 2:"},
                                {"type": "image", "image": img2},
                                {
                                    "type": "text",
                                    "text": "Name the main colors in Image 1 and Image 2 briefly.",
                                },
                            ],
                        }
                    ],
                )
            )
        elif name == "video":
            cases.append(
                (
                    "video",
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "video", "video": _make_synthetic_video()},
                                {
                                    "type": "text",
                                    "text": "Describe the motion of the red square in this short video briefly.",
                                },
                            ],
                        }
                    ],
                )
            )
    return cases


def _sync_if_nvidia(device_name: str) -> None:
    if device_name in {"nvidia", "metax"} and torch.cuda.is_available():
        torch.cuda.synchronize()


def _prepare_inputs(processor, messages: list[dict], enable_thinking: bool) -> dict:
    return processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=enable_thinking,
    )


def run_hf_cases(args, cases: list[tuple[str, list[dict]]]) -> dict:
    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    dev = torch_device(args.device)
    try:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    except TypeError:
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
    model = model.to(dev).eval()

    results = {}
    eos_id = processor.tokenizer.eos_token_id
    for case_name, messages in cases:
        inputs = _prepare_inputs(processor, messages, args.enable_thinking)
        prompt_len = int(inputs["input_ids"].shape[1])
        model_inputs = {
            k: v.to(dev) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()
        }
        _sync_if_nvidia(args.device)
        t0 = time.perf_counter()
        with torch.no_grad():
            outputs = model.generate(
                **model_inputs,
                max_new_tokens=args.max_steps,
                do_sample=False,
                pad_token_id=eos_id,
            )
        _sync_if_nvidia(args.device)
        total_ms = (time.perf_counter() - t0) * 1000.0

        generated_ids = [int(t) for t in outputs[0, prompt_len:].tolist()]
        text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        if args.ref_dir is not None:
            ref_dir = Path(args.ref_dir)
            ref_dir.mkdir(parents=True, exist_ok=True)
            with torch.no_grad():
                pos_hf, delta_hf = model.model.get_rope_index(
                    inputs["input_ids"],
                    mm_token_type_ids=inputs["mm_token_type_ids"],
                    image_grid_thw=inputs.get("image_grid_thw"),
                    video_grid_thw=inputs.get("video_grid_thw"),
                )
                if "pixel_values" in model_inputs:
                    vis_feat = model.get_image_features(
                        model_inputs["pixel_values"], model_inputs["image_grid_thw"]
                    )
                else:
                    vis_feat = model.get_video_features(
                        model_inputs["pixel_values_videos"], model_inputs["video_grid_thw"]
                    )
                vis_ref = torch.cat(vis_feat.pooler_output, dim=0).cpu().float()
                logits_ref = model(**model_inputs).logits[0, -1].cpu().float()
            torch.save(
                {
                    "rope_pos": pos_hf[:, 0, :].reshape(-1).cpu(),
                    "rope_delta": int(delta_hf.item()),
                    "vis": vis_ref,
                    "logits": logits_ref,
                },
                ref_dir / f"{case_name}.pt",
            )

        results[case_name] = {
            "prompt_len": prompt_len,
            "generated_ids": generated_ids,
            "output": text,
            "timings": {"total_ms": total_ms},
        }
    return {"backend": "hf", "model_path": model_path, "cases": results}


def run_wginfer_cases(args, cases: list[tuple[str, list[dict]]]) -> dict:
    model_path = os.path.expanduser(args.model)
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = wginfer.models.create_model("qwen3_5", model_path, wginfer_device(args.device))
    model.load_weights()

    results = {}
    for case_name, messages in cases:
        inputs = _prepare_inputs(processor, messages, args.enable_thinking)
        prompt_len = int(inputs["input_ids"].shape[1])
        timings: dict[str, float | int] = {}
        _sync_if_nvidia(args.device)
        t0 = time.perf_counter()
        out_ids = model.generate_multimodal(
            inputs["input_ids"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            pixel_values_videos=inputs.get("pixel_values_videos"),
            video_grid_thw=inputs.get("video_grid_thw"),
            mm_token_type_ids=inputs.get("mm_token_type_ids"),
            max_new_tokens=args.max_steps,
            top_k=1,
            top_p=1.0,
            temperature=1.0,
            timings=timings,
        )
        _sync_if_nvidia(args.device)
        timings["total_ms"] = (time.perf_counter() - t0) * 1000.0

        generated_ids = [int(t) for t in out_ids[prompt_len:]]
        text = processor.tokenizer.decode(generated_ids, skip_special_tokens=True)

        parity = None
        if args.ref_dir is not None:
            ref_path = Path(args.ref_dir) / f"{case_name}.pt"
            if ref_path.exists():
                ref = torch.load(ref_path, map_location="cpu", weights_only=True)
                flat_pos, rope_delta = compute_qwen3_5_rope_index(
                    inputs["input_ids"],
                    image_grid_thw=inputs.get("image_grid_thw"),
                    video_grid_thw=inputs.get("video_grid_thw"),
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                )
                rope_match = (flat_pos == ref["rope_pos"].tolist()) and (
                    rope_delta == int(ref["rope_delta"])
                )
                if "pixel_values" in inputs:
                    vis_wg = torch.from_dlpack(
                        model.encode_vision(inputs["pixel_values"], inputs["image_grid_thw"])
                    ).cpu().float()
                else:
                    vis_wg = torch.from_dlpack(
                        model.encode_vision(inputs["pixel_values_videos"], inputs["video_grid_thw"])
                    ).cpu().float()
                vis_cos = float(F.cosine_similarity(vis_wg.flatten(), ref["vis"].flatten(), dim=0))
                vis_max_diff = float((vis_wg - ref["vis"]).abs().max())

                mm_emb, pos, delta = model.prepare_multimodal_inputs(
                    inputs["input_ids"],
                    pixel_values=inputs.get("pixel_values"),
                    image_grid_thw=inputs.get("image_grid_thw"),
                    pixel_values_videos=inputs.get("pixel_values_videos"),
                    video_grid_thw=inputs.get("video_grid_thw"),
                    mm_token_type_ids=inputs.get("mm_token_type_ids"),
                )
                model.runtime_model.reset_cache()
                logits_wg = torch.from_dlpack(
                    model.runtime_model.forward_logits_embeds(mm_emb, pos, delta)
                )[-1].cpu().float()
                logits_cos = float(F.cosine_similarity(logits_wg, ref["logits"], dim=0))
                logits_max_diff = float((logits_wg - ref["logits"]).abs().max())
                wg_top5 = torch.topk(logits_wg, 5).indices.tolist()
                hf_top5 = torch.topk(ref["logits"], 5).indices.tolist()
                top5_overlap = len(set(wg_top5) & set(hf_top5))
                top1_in_hf_top3 = wg_top5[0] in hf_top5[:3]
                parity = {
                    "rope_match": rope_match,
                    "vis_cos": vis_cos,
                    "vis_max_diff": vis_max_diff,
                    "logits_cos": logits_cos,
                    "logits_max_diff": logits_max_diff,
                    "wg_top5": wg_top5,
                    "hf_top5": hf_top5,
                    "top5_overlap": top5_overlap,
                    "top1_in_hf_top3": top1_in_hf_top3,
                }

        results[case_name] = {
            "prompt_len": prompt_len,
            "generated_ids": generated_ids,
            "output": text,
            "timings": timings,
            "parity": parity,
        }
    return {"backend": "wginfer", "model_path": model_path, "cases": results}


def run_backend_subprocess(args, backend: str, ref_dir: str | None = None) -> dict:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--backend-only",
        backend,
        "--model",
        args.model,
        "--device",
        args.device,
        "--max_steps",
        str(args.max_steps),
        "--prompt",
        args.prompt,
    ]
    if ref_dir is not None:
        cmd.extend(["--ref-dir", ref_dir])
    if args.cases:
        cmd.extend(["--cases", *args.cases])
    for img_path in args.image or []:
        cmd.extend(["--image", img_path])
    if args.enable_thinking:
        cmd.append("--enable-thinking")

    completed = subprocess.run(cmd, text=True, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"{backend} subprocess failed with exit code {completed.returncode}\n"
            f"stdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
        )

    for line in reversed(completed.stdout.splitlines()):
        if line.startswith(RESULT_JSON_PREFIX):
            return json.loads(line[len(RESULT_JSON_PREFIX):])

    raise RuntimeError(
        f"Failed to parse {backend} subprocess result.\nstdout:\n{completed.stdout}\n\nstderr:\n{completed.stderr}"
    )


def _matched_prefix(a: list[int], b: list[int]) -> int:
    matched = 0
    for x, y in zip(a, b):
        if x != y:
            break
        matched += 1
    return matched


def run_split_process_mode(args) -> None:
    if args.skip_hf:
        hf_payload = None
        wg_payload = run_backend_subprocess(args, "wginfer")
    else:
        with tempfile.TemporaryDirectory() as ref_dir:
            hf_payload = run_backend_subprocess(args, "hf", ref_dir=ref_dir)
            wg_payload = run_backend_subprocess(args, "wginfer", ref_dir=ref_dir)

    case_names = list(wg_payload["cases"].keys())
    all_exact = True
    for name in case_names:
        wg = wg_payload["cases"][name]
        wt = wg["timings"]
        print(f"\n=== Case: {name} ===")
        print(
            f"wGInfer: prompt_len={wg['prompt_len']}, gen_len={len(wg['generated_ids'])}, "
            f"vision={wt.get('vision_ms', 0.0):.2f} ms, scatter={wt.get('scatter_ms', 0.0):.2f} ms, "
            f"prefill={wt.get('prefill_ms', 0.0):.2f} ms, decode={wt.get('decode_ms', 0.0):.2f} ms, "
            f"total={wt.get('total_ms', 0.0):.2f} ms"
        )
        print(f"wGInfer Output: {wg['output']}")

        if hf_payload is not None:
            hf = hf_payload["cases"][name]
            exact = wg["generated_ids"] == hf["generated_ids"]
            prefix = _matched_prefix(wg["generated_ids"], hf["generated_ids"])
            total = max(len(hf["generated_ids"]), len(wg["generated_ids"]))
            all_exact = all_exact and exact
            parity = wg.get("parity")
            if parity is not None:
                print(
                    f"Parity:  rope_match={parity['rope_match']}, vis_cos={parity['vis_cos']:.6f} "
                    f"(max_diff={parity['vis_max_diff']:.4f}), logits_cos={parity['logits_cos']:.6f} "
                    f"(max_diff={parity['logits_max_diff']:.4f}), "
                    f"top5_overlap={parity['top5_overlap']}/5, top1_in_hf_top3={parity['top1_in_hf_top3']}"
                )
            print(
                f"HF:      prompt_len={hf['prompt_len']}, gen_len={len(hf['generated_ids'])}, "
                f"total={hf['timings']['total_ms']:.2f} ms | "
                f"token_prefix_match={prefix}/{total} (exact={exact})"
            )
            print(f"HF Output:      {hf['output']}")
            if not exact:
                print(f"wGInfer tokens: {wg['generated_ids']}")
                print(f"HF tokens:      {hf['generated_ids']}")

    if args.test:
        if args.skip_hf:
            raise ValueError("--test cannot be combined with --skip-hf")
        for name in case_names:
            parity = wg_payload["cases"][name].get("parity")
            assert parity is not None, f"Missing parity record for case {name}"
            assert parity["rope_match"] is True, f"{name}: 3D M-RoPE index mismatch"
            assert parity["vis_cos"] >= 0.96, f"{name}: vis_cos={parity['vis_cos']:.6f} < 0.96"
            assert parity["logits_cos"] >= 0.995, f"{name}: logits_cos={parity['logits_cos']:.6f} < 0.995"
            assert parity["top5_overlap"] >= 4, f"{name}: top5_overlap={parity['top5_overlap']} < 4"
            assert parity["top1_in_hf_top3"] is True, f"{name}: top-1 {parity['wg_top5'][0]} not in HF top-3 {parity['hf_top5'][:3]}"
        if args.strict_tokens:
            assert all_exact, "Multimodal generated token IDs diverged between wGInfer and HuggingFace"
        print("\n\033[92mAll multimodal alignment tests passed!\033[0m")


def parse_args():
    parser = argparse.ArgumentParser(description="wGInfer Qwen3.5 multimodal end-to-end alignment CLI")
    parser.add_argument("--model", default="/home/wgreymon/models/Qwen3.5-2B", type=str)
    parser.add_argument("--device", default="nvidia", choices=["cpu", "nvidia", "metax"], type=str)
    parser.add_argument(
        "--cases",
        nargs="+",
        choices=["single_image", "multi_image", "video"],
        default=["single_image", "multi_image", "video"],
    )
    parser.add_argument("--image", action="append", default=None, help="Optional local image path(s)")
    parser.add_argument("--prompt", default="Describe this image briefly.", type=str)
    parser.add_argument("--max_steps", "--max-steps", dest="max_steps", default=32, type=int)
    parser.add_argument("--enable-thinking", action="store_true", default=False)
    parser.add_argument("--skip-hf", action="store_true", default=False)
    parser.add_argument("--test", action="store_true", default=False)
    parser.add_argument("--strict-tokens", action="store_true", default=False)
    parser.add_argument("--backend-only", choices=["hf", "wginfer"], default=None)
    parser.add_argument("--ref-dir", default=None, type=str)
    return parser.parse_args()


def main():
    if hasattr(sys.stdout, "buffer"):
        sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    args = parse_args()

    if args.backend_only is not None:
        cases = build_cases(args)
        payload = (
            run_hf_cases(args, cases)
            if args.backend_only == "hf"
            else run_wginfer_cases(args, cases)
        )
        print(RESULT_JSON_PREFIX + json.dumps(payload, ensure_ascii=False))
        return

    run_split_process_mode(args)


if __name__ == "__main__":
    main()
