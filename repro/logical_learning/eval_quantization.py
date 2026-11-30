"""8-bit and 4-bit quantization retention test for additive LoRA adapters.

Compares exact weight quantization formats used in local Apple Silicon deployment (GGUF / MLX):
  - `bf16`               : unquantized reference (bfloat16)
  - `q8_0_merged`        : GGUF Q8_0 (block-32 symmetric int8) applied to merged weights (W0 + sum dW)
  - `q4_0_merged`        : GGUF Q4_0 (block-32 symmetric int4) applied to merged weights (W0 + sum dW)
  - `q4_affine_merged`   : MLX q4 (group-64 asymmetric uint4) applied to merged weights (W0 + sum dW)
  - `q4_0_base_fp16_lora`: GGUF `--lora` / MLX `q4 + adapter` runtime mode: Q4_0 applied only to base
                           weights W0, then unquantized BF16/FP16 LoRA deltas (sum dW) added on top.

Directly tests whether small-norm rank-16 deltas survive 4-bit merge quantization
or require unmerged runtime LoRA application on top of a 4-bit base model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from benchmark_apple_silicon import REALWORLD_JA_ITEMS, parse_rw  # noqa: E402
from eval_suite_all import eval_lang, eval_nat_ja, eval_s3, generate_batch  # noqa: E402
from train_role_v2 import DEFAULT_MODEL, DEVICE, LOCAL_ONLY, chat_prompt  # noqa: E402


@torch.no_grad()
def quantize_sym_group(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Block-wise symmetric quantization matching GGUF Q8_0 (bits=8, g=32) and Q4_0 (bits=4, g=32)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    g = flat.view(-1, group_size)
    qmax = (1 << (bits - 1)) - 1  # 127 for int8, 7 for int4
    qmin = -(1 << (bits - 1))     # -128 for int8, -8 for int4
    scale = g.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12) / float(qmax)
    q = torch.round(g / scale).clamp(qmin, qmax)
    deq = (q * scale).reshape(-1)[:n].reshape(orig_shape).to(orig_dtype)
    return deq


@torch.no_grad()
def quantize_affine_group(w: torch.Tensor, bits: int, group_size: int) -> torch.Tensor:
    """Group-wise asymmetric affine quantization matching MLX q4 (bits=4, g=64)."""
    orig_shape = w.shape
    orig_dtype = w.dtype
    flat = w.float().reshape(-1)
    n = flat.numel()
    pad = (group_size - (n % group_size)) % group_size
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, device=flat.device, dtype=flat.dtype)])
    g = flat.view(-1, group_size)
    qmax = (1 << bits) - 1  # 15 for uint4
    wmin = g.amin(dim=-1, keepdim=True)
    wmax = g.amax(dim=-1, keepdim=True)
    scale = (wmax - wmin).clamp(min=1e-12) / float(qmax)
    q = torch.round((g - wmin) / scale).clamp(0, qmax)
    deq = (q * scale + wmin).reshape(-1)[:n].reshape(orig_shape).to(orig_dtype)
    return deq


@torch.no_grad()
def apply_linear_quantization(model: nn.Module, scheme: str) -> dict:
    """Quantize transformer block Linear projection weights in place (excluding embeddings & lm_head)."""
    n_tensors = 0
    rel_l2_sum = 0.0
    for name, mod in model.named_modules():
        if not isinstance(mod, nn.Linear):
            continue
        if "lm_head" in name or "embed_tokens" in name:
            continue
        w = mod.weight.data
        if scheme == "q8_0":
            wq = quantize_sym_group(w, bits=8, group_size=32)
        elif scheme == "q4_0":
            wq = quantize_sym_group(w, bits=4, group_size=32)
        elif scheme == "q4_affine":
            wq = quantize_affine_group(w, bits=4, group_size=64)
        else:
            raise ValueError(f"Unknown scheme: {scheme}")
        diff = (wq.float() - w.float()).norm().item()
        wnorm = w.float().norm().item()
        rel_l2_sum += diff / max(wnorm, 1e-12)
        mod.weight.data.copy_(wq)
        n_tensors += 1
    return {"n_linear_tensors": n_tensors, "mean_rel_l2_err": round(rel_l2_sum / max(n_tensors, 1), 6)}


def eval_realworld_fast(model, tok, batch: int) -> dict:
    prompts = [chat_prompt(tok, it["input"]) for it in REALWORLD_JA_ITEMS]
    outs, lhs = generate_batch(model, tok, prompts, batch=batch, max_new_tokens=32)
    by_cat: dict[str, dict] = {}
    ok_total = 0
    for it, resp in zip(REALWORLD_JA_ITEMS, outs):
        parsed = parse_rw(resp, it)
        ok = int(parsed == it["answer"])
        ok_total += ok
        c = by_cat.setdefault(it["category"], {"n": 0, "ok": 0})
        c["n"] += 1
        c["ok"] += ok
    return {
        "n_items": len(REALWORLD_JA_ITEMS),
        "overall_acc": round(ok_total / len(REALWORLD_JA_ITEMS), 4),
        "limit_hits": int(sum(lhs)),
        "by_category": {k: round(v["ok"] / v["n"], 4) for k, v in sorted(by_cat.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    parser.add_argument(
        "--modes",
        nargs="+",
        default=["bf16", "q8_0_merged", "q4_0_merged", "q4_affine_merged", "q4_0_base_fp16_lora"],
    )
    parser.add_argument("--suites", nargs="+", default=["nat_ja", "lang", "s3", "realworld"])
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    mid, _, rev = args.model.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=LOCAL_ONLY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    results = {"model": args.model, "adapters": [str(a) for a in args.adapters], "modes": {}}
    for mode in args.modes:
        if mode == "q4_0_base_fp16_lora" and not args.adapters:
            continue
        t0 = time.time()
        model = AutoModelForCausalLM.from_pretrained(
            mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=LOCAL_ONLY
        ).to(DEVICE)

        q_stats = {"n_linear_tensors": 0, "mean_rel_l2_err": 0.0}
        if mode == "bf16":
            for ap in args.adapters:
                model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
        elif mode == "q8_0_merged":
            for ap in args.adapters:
                model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
            q_stats = apply_linear_quantization(model, "q8_0")
        elif mode == "q4_0_merged":
            for ap in args.adapters:
                model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
            q_stats = apply_linear_quantization(model, "q4_0")
        elif mode == "q4_affine_merged":
            for ap in args.adapters:
                model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
            q_stats = apply_linear_quantization(model, "q4_affine")
        elif mode == "q4_0_base_fp16_lora":
            # Runtime LoRA path: quantize base W0 first, then add unquantized BF16 LoRA deltas.
            q_stats = apply_linear_quantization(model, "q4_0")
            for ap in args.adapters:
                model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
        else:
            raise ValueError(f"Unknown mode: {mode}")

        model.eval()
        m_out: dict = {"quant_stats": q_stats, "suites": {}}
        for s in args.suites:
            if s == "nat_ja":
                m_out["suites"]["nat_ja"] = eval_nat_ja(model, tok, batch=args.batch)
            elif s == "lang":
                m_out["suites"]["lang"] = eval_lang(model, tok, batch=args.batch)
            elif s == "s3":
                m_out["suites"]["s3"] = eval_s3(model, tok, batch=args.batch)
            elif s == "realworld":
                m_out["suites"]["realworld"] = eval_realworld_fast(model, tok, batch=args.batch)
        m_out["seconds"] = round(time.time() - t0, 1)
        results["modes"][mode] = m_out
        nat_acc = m_out["suites"].get("nat_ja", {}).get("overall_acc")
        s3_a = m_out["suites"].get("s3", {}).get("anchor", {}).get("candidate_accuracy", {}).get("C_sem")
        rw_acc = m_out["suites"].get("realworld", {}).get("overall_acc")
        print(
            f"[quant {mode}] nat_ja={nat_acc} s3_anchor={s3_a} rw={rw_acc} "
            f"rel_l2={q_stats['mean_rel_l2_err']} ({m_out['seconds']}s)",
            flush=True,
        )
        del model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=1) + "\n")
    print(f"[quant] DONE -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
