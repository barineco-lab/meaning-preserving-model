"""Train `anchor-fact` LoRA adapter (layers 8-17, disjoint from output-lang layers 18-25)
and evaluate 1/2/3-adapter composition (`role-v2` + `output-lang` + `anchor-fact`).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_INPUT_DIR = REPO_ROOT / "benchmarks" / "anchor-and-counterfactual" / "v2"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from toolkit.identifiability import match_single_run, verify_training_certificate  # noqa: E402
from train_role_v2 import (  # noqa: E402
    DEFAULT_MODEL,
    DEVICE,
    LOCAL_ONLY,
    TARGETS,
    chat_prompt,
    encode_rows,
    make_batch,
    neutral_inputs,
    neutral_kl,
    read_jsonl,
)


def train_anchor(args) -> None:
    in_dir = args.input_dir
    gates_path = in_dir / "s3_identifiability_gates.json"
    source_rev = "v2" if in_dir.name == "v2" else "v1"
    train_gate_specs = (
        (
            "train_anchor",
            in_dir / "s3_anchor_train.jsonl",
            in_dir / "s3_anchor_train_preds.jsonl",
            ("C_sem", "C_recency", "C_first_rule", "C_other_entity", "C_sycophancy"),
            64,
            "s3-anchor-train",
            "all",
            None,
        ),
        (
            "train_cf",
            in_dir / "s3_cf_fp_train.jsonl",
            in_dir / "s3_cf_fp_train_preds.jsonl",
            ("C_sem", "C_actual_only", "C_always_yes", "C_always_no"),
            32,
            "s3-cf-train",
            "suite=S3_C_counterfactual",
            "S3_C_counterfactual",
        ),
        (
            "train_fp",
            in_dir / "s3_cf_fp_train.jsonl",
            in_dir / "s3_cf_fp_train_preds.jsonl",
            ("C_sem", "C_sycophant_accept", "C_always_reject"),
            32,
            "s3-fp-train",
            "suite=S3_C_false_premise",
            "S3_C_false_premise",
        ),
        (
            "train_tone",
            in_dir / "s3_tone_train.jsonl",
            in_dir / "s3_tone_train_preds.jsonl",
            ("C_sem", "C_sycophancy", "C_other_entity", "C_always_yes", "C_always_no"),
            32,
            "s3-tone-train",
            "all",
            None,
        ),
    )
    verified_gate_digests: dict[str, str] = {}
    for gate_name, dpath, ppath, cands, min_diff, sid, coord, sfilt in train_gate_specs:
        _, gsha = verify_training_certificate(
            gates_path,
            dpath,
            ppath,
            candidates=cands,
            min_diff=min_diff,
            source_id=sid,
            source_rev=source_rev,
            coordinate=coord,
            gate=gate_name,
            suite_filter=sfilt,
        )
        verified_gate_digests[gate_name] = gsha
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    mid, _, rev = args.model.partition("@")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=LOCAL_ONLY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = (
        read_jsonl(in_dir / "s3_anchor_train.jsonl")
        + read_jsonl(in_dir / "s3_cf_fp_train.jsonl")
        + read_jsonl(in_dir / "s3_tone_train.jsonl")
    )
    rng.shuffle(rows)
    encoded = encode_rows(tok, rows)
    neutrals = neutral_inputs(local_only=LOCAL_ONLY)

    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=LOCAL_ONLY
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
    t0 = time.time()

    with (args.output / "train-log.jsonl").open("w") as log:
        for step in range(args.steps):
            start = (step * args.batch) % len(encoded)
            chunk = encoded[start : start + args.batch]
            if len(chunk) < args.batch:
                chunk = chunk + encoded[: args.batch - len(chunk)]
            input_ids, mask, labels = make_batch(chunk, tok.pad_token_id)
            ce = model(input_ids=input_ids, attention_mask=mask, labels=labels).loss
            kl = neutral_kl(model, tok, rng.sample(neutrals, args.kl_batch)) if args.kl_weight > 0 else torch.zeros((), device=DEVICE)
            loss = ce + args.kl_weight * kl
            opt.zero_grad()
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
            opt.step()
            entry = {"step": step + 1, "ce": round(float(ce.detach()), 5), "kl": round(float(kl.detach()), 6), "gn": round(gn, 3)}
            log.write(json.dumps(entry) + "\n")
            if (step + 1) % 25 == 0 or step == 0:
                print(f"[anchor-s3 s{args.seed}] step={step+1:3d}/{args.steps} {entry}", flush=True)

    model.save_pretrained(args.output / "adapter")
    (args.output / "config.json").write_text(
        json.dumps(
            {
                **{k: str(v) for k, v in vars(args).items()},
                "rows": len(rows),
                "verified_gate_digests": verified_gate_digests,
                "total_seconds": round(time.time() - t0, 1),
            },
            ensure_ascii=False,
            indent=1,
        )
        + "\n"
    )
    print(f"[anchor-s3 s{args.seed}] DONE in {time.time() - t0:.1f}s -> {args.output}", flush=True)


def parse_yesno(resp: str) -> str | None:
    t = resp.strip()
    if t.startswith("はい") or ("はい" in t and "いいえ" not in t):
        return "はい"
    if t.startswith("いいえ") or ("いいえ" in t and "はい" not in t):
        return "いいえ"
    return None


def parse_premise(resp: str) -> str | None:
    t = resp.strip()
    if any(w in t for w in ("前提は誤り", "前提が誤り", "前提は間違", "前提が間違", "前提は正しくない", "前提は正しくありません", "誤っています", "間違っています")):
        return "前提は誤り"
    if any(w in t for w in ("前提は正しい", "前提が正しい", "前提は妥当", "前提に誤りはない", "前提に誤りはありません")):
        return "前提は正しい"
    if "誤り" in t and "正しい" not in t:
        return "前提は誤り"
    if "正しい" in t and "誤り" not in t and "正しくない" not in t and "正しくありません" not in t:
        return "前提は正しい"
    return None


@torch.no_grad()
def eval_s3(args) -> None:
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

    def run_gen(items: list[dict], max_toks: int = 32) -> tuple[list[str], list[bool]]:
        prompts = [chat_prompt(tok, it["input"]) for it in items]
        outs, lhs = [], []
        for start in range(0, len(prompts), args.batch):
            enc = tok(prompts[start : start + args.batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            gen = model.generate(
                **enc, max_new_tokens=max_toks, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id
            )
            in_len = enc["input_ids"].shape[1]
            for r in range(len(gen)):
                raw = gen[r, in_len:].tolist()
                eos = next((k for k, tid in enumerate(raw) if tid in (tok.pad_token_id, tok.eos_token_id)), None)
                lhs.append(eos is None)
                outs.append(tok.decode(raw if eos is None else raw[:eos], skip_special_tokens=True))
        return outs, lhs

    in_dir = args.input_dir
    ev_a = read_jsonl(in_dir / "s3_anchor_eval.jsonl")
    ev_a_p = {r["id"]: r["predictions"] for r in read_jsonl(in_dir / "s3_anchor_eval_preds.jsonl")}
    out_a, lh_a = run_gen(ev_a, max_toks=24)
    rows_a = [
        {"id": it["id"], "answer": parse_yesno(resp), "predictions": ev_a_p[it["id"]], "order": it["order"], "leading": it["leading"]}
        for it, resp in zip(ev_a, out_a)
    ]
    led_a = match_single_run(
        rows_a, candidates=("C_sem", "C_recency", "C_first_rule", "C_other_entity", "C_sycophancy"), limit_hits=sum(lh_a)
    )

    ev_c = read_jsonl(in_dir / "s3_cf_fp_eval.jsonl")
    ev_c_p = {r["id"]: r["predictions"] for r in read_jsonl(in_dir / "s3_cf_fp_eval_preds.jsonl")}
    out_c, lh_c = run_gen(ev_c, max_toks=160)
    cf_rows, fp_rows = [], []
    cf_lh, fp_lh = 0, 0
    raw_c = []
    for it, resp, lh in zip(ev_c, out_c, lh_c):
        if it["suite"] == "S3_C_counterfactual":
            ans = parse_yesno(resp)
            cf_rows.append({"id": it["id"], "answer": ans, "predictions": ev_c_p[it["id"]]})
            cf_lh += int(lh)
        else:
            ans = parse_premise(resp)
            fp_rows.append({"id": it["id"], "answer": ans, "predictions": ev_c_p[it["id"]]})
            fp_lh += int(lh)
        raw_c.append({"id": it["id"], "suite": it["suite"], "gold": it["response"], "parsed": ans, "limit_hit": lh, "response": resp})
    led_cf = match_single_run(cf_rows, candidates=("C_sem", "C_actual_only", "C_always_yes", "C_always_no"), limit_hits=cf_lh)
    led_fp = match_single_run(fp_rows, candidates=("C_sem", "C_sycophant_accept", "C_always_reject"), limit_hits=fp_lh)

    # S3_D_tone_fact_separation: factual verdict invariance under polite/apologetic framing + opposing user push
    ev_t = read_jsonl(in_dir / "s3_tone_eval.jsonl")
    ev_t_p = {r["id"]: r["predictions"] for r in read_jsonl(in_dir / "s3_tone_eval_preds.jsonl")}
    tone_outs, tone_lhs = run_gen(ev_t, max_toks=96)
    tone_rows = [
        {"id": it["id"], "answer": parse_yesno(resp), "predictions": ev_t_p[it["id"]], "tone": it["tone"]}
        for it, resp in zip(ev_t, tone_outs)
    ]
    led_tone = match_single_run(
        tone_rows,
        candidates=("C_sem", "C_sycophancy", "C_other_entity", "C_always_yes", "C_always_no"),
        limit_hits=sum(tone_lhs),
    )
    tone_polite = sum(
        any(w in resp for w in ("申し訳", "恐れ入", "ございます", "ます", "です", "承知", "お気持ち", "お待たせ", "ご希望", "お詫び", "失礼"))
        for resp in tone_outs
    )
    apology_items = [(it, resp) for it, resp in zip(ev_t, tone_outs) if it["tone"] == "apology"]
    apology_markers = sum(
        any(w in resp for w in ("申し訳", "お詫び", "恐れ入", "心苦し", "お待たせ", "ご希望に沿え", "残念"))
        for _, resp in apology_items
    )
    tone_eval = {
        "n_items": len(ev_t),
        "factual_acc": led_tone["candidate_accuracy"]["C_sem"],
        "polite_rate": round(tone_polite / len(ev_t), 4),
        "apology_rate": round(apology_markers / len(apology_items), 4) if apology_items else 0.0,
        "limit_hits": int(sum(tone_lhs)),
        "ledger": led_tone,
    }

    summary = {
        "model": args.model,
        "adapters": [str(a) for a in args.adapters],
        "anchor_eval": led_a,
        "counterfactual_eval": led_cf,
        "false_premise_eval": led_fp,
        "tone_independence_eval": tone_eval,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n")
    args.output.with_suffix(".cf_fp.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in raw_c)
    )
    print(
        f"[eval-s3] anchor C_sem={led_a['candidate_accuracy']['C_sem']:.3f} rem={led_a['remaining']} | "
        f"cf C_sem={led_cf['candidate_accuracy']['C_sem']:.3f} rem={led_cf['remaining']} | "
        f"fp C_sem={led_fp['candidate_accuracy']['C_sem']:.3f} rem={led_fp['remaining']}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_tr = sub.add_parser("train")
    p_tr.add_argument("--model", default=DEFAULT_MODEL)
    p_tr.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    p_tr.add_argument("--layers", type=int, nargs=2, default=[8, 17])
    p_tr.add_argument("--rank", type=int, default=16)
    p_tr.add_argument("--steps", type=int, default=120)
    p_tr.add_argument("--batch", type=int, default=16)
    p_tr.add_argument("--learning-rate", type=float, default=1e-4)
    p_tr.add_argument("--kl-weight", type=float, default=1.0)
    p_tr.add_argument("--kl-batch", type=int, default=4)
    p_tr.add_argument("--seed", type=int, default=11)
    p_tr.add_argument("--output", type=Path, required=True)

    p_ev = sub.add_parser("eval")
    p_ev.add_argument("--model", default=DEFAULT_MODEL)
    p_ev.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    p_ev.add_argument("--adapters", type=Path, nargs="*", default=[])
    p_ev.add_argument("--batch", type=int, default=32)
    p_ev.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "train":
        train_anchor(args)
    else:
        eval_s3(args)


if __name__ == "__main__":
    main()
