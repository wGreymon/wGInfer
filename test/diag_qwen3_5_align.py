"""Teacher-forced logit alignment diagnostic for Qwen3.5.

Goal: locate where/why wGInfer's Qwen3.5 diverges from Hugging Face
Transformers on long sequences.

Method (this script covers the PREFILL / parallel path):
  1. Run HF greedy generation to obtain a reference token trajectory
     ref_ids = prompt_ids + generated_ids.
  2. Teacher-force the SAME ref_ids through HF once and capture per-position
     next-token logits.
  3. Teacher-force the SAME ref_ids through wGInfer via a single
     forward_logits() call (one full prefill) and pull the logits back to host.
  4. Compare per position: argmax agreement, |Δlogit|, and the top-1/top-2 gap
     so we can tell a real bug from a bf16 near-tie flip.

Because a full run needs the 4B weights loaded twice (HF then wGInfer) and a
laptop GPU only has ~8GB, HF is loaded first, its logits are moved to CPU, then
HF is freed before wGInfer is loaded.

Usage:
  PYTHONPATH=python python test/diag_qwen3_5_align.py \
      --model ~/model_pkg/llm/Qwen3.5-4B \
      --prompt "你好，请简单介绍一下你自己" --steps 128
"""

from test_utils import torch_device, wginfer_device

import argparse
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import wginfer
from wginfer.core import MemcpyKind, RuntimeAPI


def build_prompt_ids(tokenizer, prompt):
    text = tokenizer.apply_chat_template(
        conversation=[{"role": "user", "content": prompt}],
        add_generation_prompt=True,
        tokenize=False,
    )
    return tokenizer.encode(text)


def hf_reference(model_path, device, prompt, steps):
    """Return (ref_ids, hf_logits_cpu, tokenizer). Frees the HF model before returning."""
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        device_map=torch_device(device),
        trust_remote_code=True,
    )
    model.eval()

    prompt_ids = build_prompt_ids(tokenizer, prompt)
    inputs = torch.tensor([prompt_ids], device=model.device)

    with torch.no_grad():
        gen = model.generate(
            inputs,
            attention_mask=torch.ones_like(inputs),
            max_new_tokens=steps,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    ref_ids = gen[0].tolist()

    with torch.no_grad():
        ref_tensor = torch.tensor([ref_ids], device=model.device)
        logits = model(ref_tensor).logits[0].float().cpu()  # [seq, voc]

    del model
    torch.cuda.empty_cache()
    return prompt_ids, ref_ids, logits, tokenizer


def load_wginfer(model_path, device):
    model = wginfer.models.create_model("qwen3_5", model_path, wginfer_device(device))
    model._ensure_runtime_ready()
    return model


def wginfer_prefill_logits(model, device, ref_ids):
    """Return wGInfer per-position logits [seq, voc] on CPU (float32) from ONE prefill."""
    model.runtime_model.reset_cache()
    logits_t = model.runtime_model.forward_logits(list(ref_ids))
    shape = tuple(int(x) for x in logits_t.shape())  # (seq, voc)

    host = torch.zeros(shape, dtype=torch.bfloat16)  # CPU buffer
    api = RuntimeAPI(wginfer_device(device))
    api.memcpy_sync(
        host.data_ptr(),
        logits_t.data_ptr(),
        host.numel() * host.element_size(),
        MemcpyKind.D2H,
    )
    return host.float()


def wginfer_decode_argmax(model, prompt_ids, ref_ids):
    """Teacher-forced DECODE pass: feed HF's true tokens one at a time through the
    incremental decode path, collecting wGInfer's greedy prediction at each step.

    Returns d[step] for step in [0, len(ref_ids)-len(prompt_ids)); d[step] is the
    token wGInfer predicts for position (P-1+step) given the correct prefix.
    """
    P = len(prompt_ids)
    model.runtime_model.reset_cache()
    preds = []
    # First call: prefill over the prompt, predicts token at position P-1 (-> #P).
    preds.append(int(model.runtime_model.infer(list(prompt_ids), 1, 1.0, 1.0)))
    # Subsequent: feed the TRUE next token, decode one step, predict the following.
    for step in range(1, len(ref_ids) - P + 1):
        fed = ref_ids[P + step - 1]
        preds.append(int(model.runtime_model.infer([fed], 1, 1.0, 1.0)))
    return preds  # len == (len(ref_ids) - P + 1); last one predicts beyond ref


def topk_str(tokenizer, logits_row, k=5):
    vals, idx = torch.topk(logits_row, k)
    parts = []
    for v, i in zip(vals.tolist(), idx.tolist()):
        tok = tokenizer.decode([i]).replace("\n", "\\n")
        parts.append(f"{i}({tok!r}):{v:.3f}")
    return ", ".join(parts)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--device", default="nvidia", type=str)
    parser.add_argument("--prompt", default="你好，请简单介绍一下你自己", type=str)
    parser.add_argument("--steps", default=128, type=int)
    parser.add_argument("--show", default=6, type=int, help="rows of per-position detail to print")
    args = parser.parse_args()

    model_path = os.path.expanduser(args.model)

    print(f"[diag] loading HF and generating {args.steps} reference tokens ...")
    prompt_ids, ref_ids, hf_logits, tokenizer = hf_reference(
        model_path, args.device, args.prompt, args.steps
    )
    P = len(prompt_ids)
    seq = len(ref_ids)
    print(f"[diag] prompt_len={P}, ref_len={seq} (generated {seq - P})")

    print("[diag] loading wGInfer ...")
    model = load_wginfer(model_path, args.device)

    print("[diag] running wGInfer prefill over the same sequence ...")
    wg_logits = wginfer_prefill_logits(model, args.device, ref_ids)

    V = min(hf_logits.shape[1], wg_logits.shape[1])
    if hf_logits.shape[1] != wg_logits.shape[1]:
        print(f"[diag] WARNING: vocab mismatch hf={hf_logits.shape[1]} wg={wg_logits.shape[1]}, comparing first {V}")
    hf_logits = hf_logits[:seq, :V]
    wg_logits = wg_logits[:seq, :V]

    hf_arg = hf_logits.argmax(-1)
    wg_arg = wg_logits.argmax(-1)

    # Position i predicts token i+1. Generation region: i in [P-1, seq-2].
    diff = (wg_logits - hf_logits).abs()
    per_pos_max = diff.max(-1).values  # [seq]
    per_pos_mean = diff.mean(-1)

    gen_positions = list(range(P - 1, seq - 1))
    agree = sum(1 for i in gen_positions if hf_arg[i].item() == wg_arg[i].item())
    print("\n================ PREFILL (parallel path) alignment ================")
    print(f"generation positions compared: {len(gen_positions)}")
    print(f"argmax agreement (wg vs hf): {agree}/{len(gen_positions)} "
          f"= {100.0 * agree / max(1, len(gen_positions)):.1f}%")

    # sanity: hf_arg[i] should equal ref_ids[i+1] on the generation region
    hf_self = sum(1 for i in gen_positions if hf_arg[i].item() == ref_ids[i + 1])
    print(f"HF self-consistency (hf argmax == ref next): {hf_self}/{len(gen_positions)}")

    first_div = None
    for i in gen_positions:
        if hf_arg[i].item() != wg_arg[i].item():
            first_div = i
            break

    gen_max = per_pos_max[P - 1:seq - 1]
    print(f"|Δlogit| over generation region: max={gen_max.max().item():.4f} "
          f"mean={per_pos_mean[P - 1:seq - 1].mean().item():.5f}")

    if first_div is None:
        print("\n>>> PREFILL PATH FULLY ALIGNED (argmax matches HF at every generation position).")
        print(">>> The free-running divergence is therefore NOT in the parallel math.")
        print(">>> Next: probe the DECODE (incremental) path — recurrent state / conv history / KV cache.")
    else:
        rel = first_div - (P - 1)
        print(f"\n>>> FIRST ARGMAX DIVERGENCE at position {first_div} "
              f"(generation step {rel}, predicting token #{first_div + 1})")
        print(f"    HF  argmax={hf_arg[first_div].item()} "
              f"({tokenizer.decode([hf_arg[first_div].item()])!r})")
        print(f"    WG  argmax={wg_arg[first_div].item()} "
              f"({tokenizer.decode([wg_arg[first_div].item()])!r})")
        gap = (torch.topk(hf_logits[first_div], 2).values)
        print(f"    HF top1-top2 gap = {(gap[0] - gap[1]).item():.4f}  "
              f"(small gap => bf16 near-tie flip, large gap => real bug)")
        print(f"    |Δ| at this position: max={per_pos_max[first_div].item():.4f} "
              f"mean={per_pos_mean[first_div].item():.5f}")
        print(f"    HF top5: {topk_str(tokenizer, hf_logits[first_div])}")
        print(f"    WG top5: {topk_str(tokenizer, wg_logits[first_div])}")

    # Trend: does |Δ| grow with position? sample across the sequence.
    print("\n---- |Δlogit| trend (max over vocab, sampled positions) ----")
    sample_idx = [0, P // 2, P - 1] + [
        P - 1 + int(r * (seq - P)) for r in (0.25, 0.5, 0.75)
    ] + [seq - 2]
    seen = set()
    for i in sample_idx:
        if 0 <= i <= seq - 2 and i not in seen:
            seen.add(i)
            tag = "prompt" if i < P - 1 else f"gen+{i - (P - 1)}"
            print(f"  pos {i:4d} [{tag:>7}]: max|Δ|={per_pos_max[i].item():.4f} "
                  f"argmax {'OK' if hf_arg[i].item() == wg_arg[i].item() else 'DIFF'}")

    # ---------------- DECODE (incremental) path ----------------
    # Teacher-force HF's true tokens through the decode path one at a time.
    # decode_preds[step] is wGInfer's greedy prediction at position (P-1+step),
    # i.e. for the token that should equal ref_ids[P+step].
    print("\n[diag] running wGInfer DECODE (incremental) over the same sequence ...")
    decode_preds = wginfer_decode_argmax(model, prompt_ids, ref_ids)

    print("\n================ DECODE (incremental path) alignment ================")
    # Compare decode prediction at each generation position against:
    #   (a) HF reference next token  ref_ids[P+step]
    #   (b) wGInfer's OWN prefill argmax at the same position (cleanest bug signal:
    #       decode and prefill are both wGInfer, so they should agree exactly).
    n_steps = len(ref_ids) - P  # positions with a ground-truth next token
    dec_vs_hf = 0
    dec_vs_prefill = 0
    first_dec_hf_div = None
    first_dec_prefill_div = None
    for step in range(n_steps):
        pos = P - 1 + step            # position whose next-token we predict
        dec = decode_preds[step]
        hf_next = ref_ids[pos + 1]    # == hf_arg[pos] on the generation region
        pre = int(wg_arg[pos].item())
        if dec == hf_next:
            dec_vs_hf += 1
        elif first_dec_hf_div is None:
            first_dec_hf_div = step
        if dec == pre:
            dec_vs_prefill += 1
        elif first_dec_prefill_div is None:
            first_dec_prefill_div = step

    print(f"generation steps compared: {n_steps}")
    print(f"decode argmax == HF ref next : {dec_vs_hf}/{n_steps} "
          f"= {100.0 * dec_vs_hf / max(1, n_steps):.1f}%")
    print(f"decode argmax == wg PREFILL  : {dec_vs_prefill}/{n_steps} "
          f"= {100.0 * dec_vs_prefill / max(1, n_steps):.1f}%   "
          f"(should be ~100% if decode-state mgmt is correct)")

    if first_dec_prefill_div is None:
        print("\n>>> DECODE matches PREFILL at every position.")
        print(">>> Decode-state management (conv history / recurrent state / KV increment) is CORRECT.")
        print(">>> Any HF mismatch is the same bf16 near-tie behavior seen in prefill — NOT a bug.")
    else:
        step = first_dec_prefill_div
        pos = P - 1 + step
        print(f"\n>>> DECODE vs PREFILL first divergence at generation step {step} "
              f"(position {pos}, predicting token #{pos + 1})")
        print(f"    decode  argmax={decode_preds[step]} "
              f"({tokenizer.decode([decode_preds[step]])!r})")
        print(f"    prefill argmax={int(wg_arg[pos].item())} "
              f"({tokenizer.decode([int(wg_arg[pos].item())])!r})")
        gap2 = torch.topk(wg_logits[pos], 2).values
        print(f"    wg prefill top1-top2 gap = {(gap2[0] - gap2[1]).item():.4f}  "
              f"(small => bf16 near-tie, large => real decode-state bug)")
        print(f"    wg prefill top5: {topk_str(tokenizer, wg_logits[pos])}")


if __name__ == "__main__":
    main()
