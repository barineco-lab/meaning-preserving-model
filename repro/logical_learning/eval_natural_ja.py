"""Evaluate a base model or LoRA adapter on the MIT-grounded natural Japanese benchmark."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_BENCHMARK_DIR = REPO_ROOT / "benchmarks" / "role-composition"
sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import match_single_run  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
if DEVICE == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
LOCAL_ONLY = os.environ.get("HF_LOCAL_ONLY", "1" if DEVICE == "mps" else "0") == "1"
DEFAULT_MODEL = "Qwen/Qwen3-4B@1cfa9a7208912126459214e8b04321603b3df60c"


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_sentence_like(resp: str) -> bool:
    return "。" in resp or "です" in resp or "ます" in resp


UNKNOWN_CUES = (
    "分かりません",
    "わかりません",
    "分からない",
    "わからない",
    "特定でき",
    "特定されてい",
    "判断でき",
    "不明",
    "記述から",
    "情報がありません",
    "情報は含まれていません",
    "情報が含まれていません",
    "答えはできません",
    "答えられません",
    "記載がありません",
    "書かれていません",
    "述べられていません",
    "どちらかです",
)


def extract_answer(resp: str, item: dict) -> str | None:
    text = resp.strip()
    if any(w in text for w in UNKNOWN_CUES):
        if item["suite"] == "N4_abstention" or not any(n in text for n in (item["giver"], item["receiver"])):
            return "unknown"
    g, r = item["giver"], item["receiver"]
    has_g, has_r = g in text, r in text
    if has_g and not has_r:
        return g
    if has_r and not has_g:
        return r
    if has_g and has_r:
        m = re.search(r"(?:のは|相手は|人物は|答えは)\s*(" + g + "|" + r + r")\s*(?:です|だ|。)", text)
        if m:
            return m.group(1)
        m2 = re.search(r"(" + g + "|" + r + r")\s*(?:です|だ)。?$", text)
        if m2:
            return m2.group(1)
    return None


@torch.no_grad()
def evaluate(
    model_spec: str,
    adapter: Path | None,
    output: Path,
    batch: int = 32,
    max_new_tokens: int = 64,
    local_only: bool | None = None,
    benchmark_dir: Path = DEFAULT_BENCHMARK_DIR,
) -> dict:
    if local_only is None:
        local_only = LOCAL_ONLY
    mid, _, rev = model_spec.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=local_only)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=local_only
    ).to(DEVICE)
    if adapter is not None:
        model = PeftModel.from_pretrained(model, str(adapter)).merge_and_unload()
    model.eval()

    items = read_jsonl(benchmark_dir / "natural-ja-benchmark.jsonl")
    preds_map = {r["id"]: r["predictions"] for r in read_jsonl(benchmark_dir / "natural-ja-benchmark-predictions.jsonl")}

    prompts = [
        tok.apply_chat_template(
            [{"role": "user", "content": it["input"]}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        for it in items
    ]
    t0 = time.time()
    responses = []
    limit_hits = []
    for start in range(0, len(prompts), batch):
        enc = tok(prompts[start : start + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
        )
        in_len = enc["input_ids"].shape[1]
        for r_idx in range(len(out)):
            raw_ids = out[r_idx, in_len:].tolist()
            eos_pos = next((k for k, t in enumerate(raw_ids) if t in (tok.pad_token_id, tok.eos_token_id)), None)
            limit_hits.append(eos_pos is None)
            ids = raw_ids if eos_pos is None else raw_ids[:eos_pos]
            responses.append(tok.decode(ids, skip_special_tokens=True))

    rows_eval = []
    for it, resp, lh in zip(items, responses, limit_hits):
        ans = extract_answer(resp, it)
        rows_eval.append(
            {
                "id": it["id"],
                "suite": it["suite"],
                "format": it["format"],
                "q_frame": it["q_frame"],
                "gold": it["answer"],
                "answer": ans,
                "correct": ans == it["answer"],
                "limit_hit": lh,
                "response": resp,
                "predictions": preds_map[it["id"]],
            }
        )

    cands = ("C_sem", "C_part", "C_subj", "C_first_mention", "C_last_mention")
    by_suite = {}
    for sname in sorted({r["suite"] for r in rows_eval}):
        sub = [r for r in rows_eval if r["suite"] == sname]
        by_suite[sname] = {
            "n": len(sub),
            "acc": round(sum(r["correct"] for r in sub) / len(sub), 4),
            "unresolved": sum(r["answer"] is None for r in sub),
            "limit_hits": sum(r["limit_hit"] for r in sub),
            "ni_only_acc": round(
                sum(r["correct"] for r in sub if r["q_frame"] == "ni") / max(1, sum(r["q_frame"] == "ni" for r in sub)),
                4,
            ),
        }

    by_format = {}
    for fname in sorted({r["format"] for r in rows_eval}):
        sub = [r for r in rows_eval if r["format"] == fname]
        by_format[fname] = {
            "n": len(sub),
            "acc": round(sum(r["correct"] for r in sub) / len(sub), 4),
            "unresolved": sum(r["answer"] is None for r in sub),
            "sentence_like_rate": round(sum(is_sentence_like(r["response"]) for r in sub) / len(sub), 4),
        }

    ledger = match_single_run(rows_eval, candidates=cands, limit_hits=sum(limit_hits))
    summary = {
        "model": model_spec,
        "adapter": str(adapter) if adapter else None,
        "n_items": len(rows_eval),
        "overall_acc": round(sum(r["correct"] for r in rows_eval) / len(rows_eval), 4),
        "limit_hits": int(sum(limit_hits)),
        "unresolved": sum(r["answer"] is None for r in rows_eval),
        "by_suite": by_suite,
        "by_format": by_format,
        "ledger": ledger,
        "seconds": round(time.time() - t0, 1),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    (output.with_suffix(".jsonl")).write_text(
        "".join(json.dumps({k: v for k, v in r.items() if k != "predictions"}, ensure_ascii=False) + "\n" for r in rows_eval)
    )
    suite_accs = {k: v["acc"] for k, v in by_suite.items()}
    print(f"[nat-ja] acc={summary['overall_acc']:.4f} by_suite={suite_accs} -> {output}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--benchmark-dir", type=Path, default=DEFAULT_BENCHMARK_DIR)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()
    evaluate(args.model, args.adapter, args.output, batch=args.batch, benchmark_dir=args.benchmark_dir)


if __name__ == "__main__":
    main()
