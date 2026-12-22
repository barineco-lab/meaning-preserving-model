"""Train Japanese Role Composition v2 LoRA adapter (layers 0-15).

Offline-capable (uses cached Qwen3 models & JCommonsenseQA neutral KL anchor on MPS or CUDA).
Enforces pre-training identifiability certificate check before starting training.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import pyarrow.parquet
import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "role-composition"
sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import verify_training_certificate  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
LOCAL_ONLY = os.environ.get("HF_LOCAL_ONLY", "1" if DEVICE == "mps" else "0") == "1"
DEFAULT_MODEL = "Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
END = "<|im_end|>"
JCQA = "sbintuitions/JCommonsenseQA"
JCQA_REV = "b72d3115609bed00c386701fcb40234a1fd08c7a"
JCQA_INST = "次の質問に最も適切な選択肢を一つ選んでください。選択肢の番号だけで答えてください。"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def chat_prompt(tok, content: str) -> str:
    try:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
        )


def neutral_inputs(local_only: bool | None = None) -> list[str]:
    if local_only is None:
        local_only = LOCAL_ONLY
    path = hf_hub_download(
        JCQA, "data/train-00000-of-00001.parquet", repo_type="dataset", revision=JCQA_REV, local_files_only=local_only
    )
    rows = pyarrow.parquet.read_table(path).to_pylist()
    return [
        JCQA_INST + f"\n質問: {r['question']}\n" + "\n".join(f"{i}. {r[f'choice{i}']}" for i in range(5))
        for r in rows
    ]


def encode_rows(tok, rows: list[dict], end_tok: str | None = None) -> list[tuple[list[int], int]]:
    eos = end_tok if end_tok is not None else (END if (tok.eos_token == END or "Qwen3" in getattr(tok, "name_or_path", "")) else (tok.eos_token or ""))
    out = []
    for r in rows:
        head = tok(chat_prompt(tok, r["input"]), add_special_tokens=False)["input_ids"]
        tail = tok(r["response"] + eos, add_special_tokens=False)["input_ids"]
        out.append((head + tail, len(head)))
    return out


def make_batch(encoded: list[tuple[list[int], int]], pad: int):
    width = max(len(ids) for ids, _ in encoded)
    input_ids = torch.full((len(encoded), width), pad, dtype=torch.long)
    labels = torch.full((len(encoded), width), -100, dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.long)
    for i, (ids, head) in enumerate(encoded):
        input_ids[i, : len(ids)] = torch.tensor(ids)
        labels[i, head : len(ids)] = torch.tensor(ids[head:])
        mask[i, : len(ids)] = 1
    return input_ids.to(DEVICE), mask.to(DEVICE), labels.to(DEVICE)


def neutral_kl(model, tok, texts: list[str]) -> torch.Tensor:
    enc = tok([chat_prompt(tok, t) for t in texts], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    adapted = torch.log_softmax(model(**enc).logits.float(), -1)
    with torch.no_grad(), model.disable_adapter():
        base = torch.log_softmax(model(**enc).logits.float(), -1)
    keep = enc["attention_mask"].bool()
    return (base.exp() * (base - adapted)).sum(-1)[keep].mean()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--data", type=Path, default=DEFAULT_BENCHMARK_DIR / "v2.1" / "role-v2-train.jsonl")
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--cert", type=Path, default=DEFAULT_BENCHMARK_DIR / "v2.1" / "train-identifiability-certificate.json")
    parser.add_argument("--source-id")
    parser.add_argument("--source-rev")
    parser.add_argument("--coordinate", default="train_all")
    parser.add_argument("--layers", type=int, nargs=2, default=[0, 15], metavar=("FIRST", "LAST"))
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

    preds_path = args.predictions or args.data.with_name(f"{args.data.stem}-predictions.jsonl")
    is_v21 = "v2.1" in args.data.parts
    source_id = args.source_id or ("role-v2.1-train" if is_v21 else "role-v2-train")
    source_rev = args.source_rev or ("v2.1" if is_v21 else "v2")
    _, cert_sha256 = verify_training_certificate(
        args.cert,
        args.data,
        preds_path,
        candidates=("C_sem", "C_part", "C_subj", "C_alt", "C_alt_stem", "C_first_mention", "C_last_mention"),
        semantic_candidate="C_sem",
        min_diff=64,
        source_id=source_id,
        source_rev=source_rev,
        coordinate=args.coordinate,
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
                print(f"[role-v2 s{args.seed}] step={step+1:3d}/{args.steps} {entry}", flush=True)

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
    print(f"[role-v2 s{args.seed}] DONE in {time.time() - t_start:.1f}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
