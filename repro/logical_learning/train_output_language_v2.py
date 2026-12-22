"""Train Output-Language v2 LoRA adapter (default layers 18-25, rank 16).

Offline-capable (uses cached Qwen3 models & JCommonsenseQA neutral KL anchor on MPS or CUDA).
Enforces pre-training identifiability certificate check (`STATUS_CONFIRMED` and singleton
equivalence classes) before starting training.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "output-language"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from toolkit.identifiability import verify_training_certificate  # noqa: E402
from train_role_v2 import (  # noqa: E402
    DEFAULT_MODEL,
    DEVICE,
    LOCAL_ONLY,
    TARGETS,
    encode_rows,
    make_batch,
    neutral_inputs,
    neutral_kl,
    read_jsonl,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_BENCHMARK_DIR / "language-v2-train.jsonl")
    parser.add_argument(
        "--predictions",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR / "language-v2-train-predictions.jsonl",
    )
    parser.add_argument(
        "--cert",
        type=Path,
        default=DEFAULT_BENCHMARK_DIR / "language-v2-train-identifiability-certificate.json",
    )
    parser.add_argument("--layers", type=int, nargs=2, default=[18, 25], metavar=("FIRST", "LAST"))
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--kl-weight", type=float, default=1.0)
    parser.add_argument("--kl-batch", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--local-only", action="store_true", default=LOCAL_ONLY)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    _, cert_sha256 = verify_training_certificate(
        args.cert,
        args.data,
        args.predictions,
        candidates=(
            "C_sem",
            "C_context_lang",
            "C_inst_lang",
            "C_part",
            "C_other_entity",
            "C_always_ja",
            "C_always_en",
            "C_always_zh",
        ),
        semantic_candidate="C_sem",
        min_diff=64,
        source_id="output-language-v2-train",
        source_rev="v2",
        coordinate="train_all",
    )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    mid, _, rev = args.model.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=args.local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = read_jsonl(args.data)
    rng.shuffle(rows)
    encoded = encode_rows(tok, rows)
    neutrals = neutral_inputs(local_only=args.local_only) if args.kl_weight > 0 else []

    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=args.local_only
    ).to(DEVICE)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    layers = list(range(args.layers[0], args.layers[1] + 1))
    model = get_peft_model(
        model,
        LoraConfig(
            r=args.rank,
            lora_alpha=2 * args.rank,
            lora_dropout=0.0,
            target_modules=TARGETS,
            layers_to_transform=layers,
            task_type="CAUSAL_LM",
        ),
    )
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.learning_rate, weight_decay=0.0)
    model.train()
    args.output.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    with (args.output / "train-log.jsonl").open("w") as log:
        for step in range(args.steps):
            began = time.monotonic()
            start = (step * args.batch) % len(encoded)
            chunk = encoded[start : start + args.batch]
            if len(chunk) < args.batch:
                chunk = chunk + encoded[: args.batch - len(chunk)]
            input_ids, mask, labels = make_batch(chunk, tok.pad_token_id)
            ce = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
            kl = (
                neutral_kl(model, tok, rng.sample(neutrals, args.kl_batch))
                if args.kl_weight > 0
                else torch.zeros((), device=DEVICE)
            )
            loss = ce + args.kl_weight * kl
            opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, args.grad_clip))
            opt.step()
            entry = {
                "step": step + 1,
                "ce": round(float(ce.detach()), 5),
                "kl": round(float(kl.detach()), 6),
                "grad_norm": round(gn, 3),
                "seconds": round(time.monotonic() - began, 3),
            }
            log.write(json.dumps(entry) + "\n")
            if (step + 1) % 25 == 0 or step == 0:
                print(f"[output-lang-v2 s{args.seed}] step={step+1:3d}/{args.steps} {entry}", flush=True)

    model.save_pretrained(args.output / "adapter")
    (args.output / "config.json").write_text(
        json.dumps(
            {
                **{k: str(v) for k, v in vars(args).items()},
                "device": DEVICE,
                "rows": len(rows),
                "cert_sha256": cert_sha256,
                "total_seconds": round(time.time() - t_start, 1),
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(f"[output-lang-v2 s{args.seed}] DONE in {time.time() - t_start:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
