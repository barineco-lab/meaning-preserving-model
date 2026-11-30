"""Layer-wise causal activation patching on natural Japanese role stimuli.

Measures whether a trained role adapter (`role-v2` vs `role-v1` vs `base`) causally computes
semantic role assignment (`N1_ni_giver_active` and `N2_ni_agent_passive` giver/recipient swap
under `に`) inside the targeted lower-layer band (`layers 0-15`), rather than merely shifting
final-layer output priors.

Applies leak-free single-layer activation patching with guaranteed hook removal across 9 evenly
spaced layers of the decoder.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_BENCHMARK = REPO_ROOT / "benchmarks" / "role-composition" / "natural-ja-benchmark.jsonl"
sys.path.insert(0, str(HERE))

from train_role_v2 import DEFAULT_MODEL, DEVICE, LOCAL_ONLY, chat_prompt, read_jsonl  # noqa: E402


def build_minimal_pairs(benchmark_path: Path = DEFAULT_BENCHMARK, limit: int = 64) -> list[dict]:
    """Build minimal counterfactual pairs from `natural-ja-benchmark.jsonl`.

    Each pair reverses the two participant names `(A, B) -> (B, A)` in `N1_ni_giver_active`
    and `N2_ni_agent_passive` while keeping the question identical.
    """
    items = [
        r
        for r in read_jsonl(benchmark_path)
        if r["format"] == "name_or_unk" and r["suite"] in ("N1_ni_giver_active", "N2_ni_agent_passive") and r["q_frame"] == "ni"
    ]
    pairs = []
    for r in items[:limit]:
        a, b = r["giver"], r["receiver"]
        base_inp = r["input"]
        swapped = base_inp.replace(a, "\x00A\x00").replace(b, a).replace("\x00A\x00", b)
        ans = r["answer"]
        oth = b if ans == a else a
        pairs.append(
            {
                "id": r["id"],
                "suite": r["suite"],
                "base_input": base_inp,
                "cf_input": swapped,
                "base_ans": ans,
                "cf_ans": oth,
            }
        )
    return pairs


@torch.no_grad()
def run_patching(model, tok, pairs: list[dict], batch: int = 32) -> dict:
    n_layers = model.config.num_hidden_layers
    layers = [b * n_layers // 9 + n_layers // 9 - 1 for b in range(9)]
    decoder = model.model

    def tok_id(name: str) -> int:
        return tok.encode(name, add_special_tokens=False)[0]

    base_prompts = [chat_prompt(tok, p["base_input"]) for p in pairs]
    cf_prompts = [chat_prompt(tok, p["cf_input"]) for p in pairs]
    answers = [(tok_id(p["base_ans"]), tok_id(p["cf_ans"])) for p in pairs]

    def forward_pass(prompts, record_layers=(), patch=None):
        buf = {}
        handles = []

        def make_hook(l_idx):
            def fn(module, args, output):
                h = output[0] if isinstance(output, tuple) else output
                if patch is not None and patch[0] == l_idx:
                    h = h.clone()
                    # Patch last-K shared suffix tokens (question + prompt ending) where lengths match
                    p_src = patch[1].to(h.dtype)
                    k_tok = min(h.shape[1], p_src.shape[1])
                    h[:, -k_tok:, :] = p_src[:, -k_tok:, :]
                    output = (h,) + tuple(output[1:]) if isinstance(output, tuple) else h
                if l_idx in record_layers:
                    buf[l_idx] = h.detach().cpu()
                return output
            return fn

        hook_set = set(record_layers) | ({patch[0]} if patch is not None else set())
        try:
            for l_idx in hook_set:
                handles.append(decoder.layers[l_idx].register_forward_hook(make_hook(l_idx)))
            enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            logits = model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            return lp.cpu(), buf
        finally:
            for h in handles:
                h.remove()

    base_diffs, cf_diffs = [], []
    ta_num = {l: 0.0 for l in layers}
    ta_den = 0.0
    for start in range(0, len(pairs), batch):
        bp = base_prompts[start : start + batch]
        cp = cf_prompts[start : start + batch]
        ans_c = answers[start : start + batch]
        lp_b, _ = forward_pass(bp, record_layers=())
        lp_c, buf_c = forward_pass(cp, record_layers=layers)
        db = torch.tensor([lp_b[i, a] - lp_b[i, b] for i, (a, b) in enumerate(ans_c)])
        dc = torch.tensor([lp_c[i, a] - lp_c[i, b] for i, (a, b) in enumerate(ans_c)])
        base_diffs.append(db)
        cf_diffs.append(dc)
        ta_den += float((dc - db).sum())
        for l_idx in layers:
            # Patch only the final 16 tokens (question + chat turn ending) so description text stays base
            src_tail = buf_c[l_idx][:, -16:, :].to(DEVICE)
            lp_p, _ = forward_pass(bp, record_layers=(), patch=(l_idx, src_tail))
            dp = torch.tensor([lp_p[i, a] - lp_p[i, b] for i, (a, b) in enumerate(ans_c)])
            ta_num[l_idx] += float((dp - db).sum())

    bd_all = torch.cat(base_diffs)
    cd_all = torch.cat(cf_diffs)
    return {
        "n_pairs": len(pairs),
        "base_margin_mean": round(float(bd_all.mean()), 4),
        "cf_margin_mean": round(float(cd_all.mean()), 4),
        "base_acc": round(float((bd_all > 0).float().mean()), 4),
        "cf_acc": round(float((cd_all < 0).float().mean()), 4),
        "total_effect": round(ta_den / len(pairs), 4),
        "layers": layers,
        "TA_by_layer": {
            f"L{l}": round(ta_num[l] / ta_den, 4) if abs(ta_den) > 1e-6 else None for l in layers
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    t0 = time.time()
    mid, _, rev = args.model.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=LOCAL_ONLY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=LOCAL_ONLY
    ).to(DEVICE)
    for ap in args.adapters:
        model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    model.eval()

    pairs = build_minimal_pairs(benchmark_path=args.benchmark, limit=args.limit)
    res = run_patching(model, tok, pairs)
    res["model"] = args.model
    res["adapters"] = [str(a) for a in args.adapters]
    res["seconds"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"[patching] base_acc={res['base_acc']} te={res['total_effect']} TA={res['TA_by_layer']}", flush=True)


if __name__ == "__main__":
    main()
