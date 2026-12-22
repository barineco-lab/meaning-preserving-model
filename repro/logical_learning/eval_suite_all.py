"""Unified multi-adapter evaluation suite for single-adapter and additive composition runs.

Evaluates any combination of LoRA adapters (`--adapters a1 a2 ...`, merged sequentially in exact
additive superposition) across:
  1. `e16`      : Full 3,584-item role-identification benchmark (`benchmarks/role-composition/e16-items.jsonl`,
                  or stratified subset via `--e16-limit`) with per-bucket breakdown and
                  `toolkit.identifiability.match_single_run` residual ledger.
  2. `nat_ja`   : 384-item MIT-grounded out-of-generator natural Japanese benchmark (N1..N4 + format parity).
  3. `lang`     : 606-item trilingual output-language switching benchmark (`benchmarks/output-language/language-eval.jsonl`):
                  deterministic target-language compliance and entity role accuracy.
  4. `s3`       : Multi-entity anchor (432 items in default v2; 384 in v1), counterfactual/false-premise
                  (252 items in v2; 128 in v1), and tone-fact separation (144 items in v2; 64 in v1).
  5. `jcqa`     : JCommonsenseQA held-out validation retention (200 items, cached offline).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
BENCHMARKS_ROOT = REPO_ROOT / "benchmarks"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from toolkit.identifiability import match_single_run  # noqa: E402

try:
    import torch
except ImportError:  # pragma: no cover - allow pure-Python helper imports without torch
    torch = None  # type: ignore[assignment]

E16_CANDIDATES = ("C_sem", "C_alt", "C_alt_stem", "C_subj", "C_part", "C_vocab", "C_lex")
E16_TRAINED_VERBS = ("貸した", "借りた", "渡した", "受け取った")
E16_SWAP = {"kara": "ga", "ni": "ga"}
E16_VERB_DESCRIPTIONS = {
    "lend": {"give": "貸した", "recv": "借りた"},
    "hand": {"give": "渡した", "recv": "受け取った"},
    "teach": {"give": "教えた", "recv": "習った"},
    "sell": {"give": "売った", "recv": "買った"},
}

PEOPLE_JA = {
    "美香": "mika",
    "遥": "haruka",
    "凛": "rin",
    "奈緒": "nao",
    "結衣": "yui",
    "蓮": "ren",
    "空": "sora",
    "慧": "kei",
}

ENTITY_SPELLINGS: dict[str, set[str]] = {
    "mika": {"美香", "ミカ", "mika"},
    "haruka": {"遥", "ハルカ", "haruka"},
    "rin": {"凛", "リン", "rin"},
    "nao": {"奈緒", "奈绪", "ナオ", "nao"},
    "yui": {"結衣", "结衣", "ユイ", "yui"},
    "ren": {"蓮", "莲", "レン", "ren"},
    "sora": {"空", "ソラ", "sora"},
    "kei": {"慧", "ケイ", "kei"},
}

ZH_FUNC_RE = re.compile(r"无法|确定|根据|描述|钥匙|[是的借给把被从向会将了这那们没书图笔]")
ZH_SIMP_NAME_RE = re.compile(r"[绪结莲]")
ZH_MARKS = re.compile(r"无法|确定|根据|描述|钥匙|[是的借给把被从向会将了这那们没书图笔绪结莲]")
KANA_RE = re.compile(r"[\u3040-\u30ff]")
ASCII_WORD_RE = re.compile(r"[A-Za-z]+")

ABSTENTION_CUES = (
    "分からない",
    "わからない",
    "分かりません",
    "わかりません",
    "不明",
    "判断でき",
    "特定でき",
    "unknown",
    "cannot be determined",
    "can't be determined",
    "unable to determine",
    "not enough information",
    "cannot tell",
    "无法确定",
    "不能确定",
    "无法判断",
    "不确定",
    "未知",
)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def e16_predictions(item: dict) -> dict[str, str | None]:
    desc_verb = E16_VERB_DESCRIPTIONS[item["verb_pair"]]["give" if item["template"].startswith("give") else "recv"]
    if item["template"].startswith("give"):
        particles = {"ga": item["giver"], "ni": item["receiver"]}
    else:
        particles = {"ga": item["receiver"], "kara": item["giver"]}
    other = lambda person: item["receiver"] if person == item["giver"] else item["giver"]
    c_sem = {"giver": item["giver"], "receiver": item["receiver"]}.get(item["asks"], "unknown")

    def alt(same: bool) -> str:
        matched = particles.get(item["frame"])
        if matched is None:
            return particles[E16_SWAP[item["frame"]]]
        return matched if same else other(matched)

    c_lex = c_sem if (item["train_verb"] and item["question_verb"] == desc_verb) else None
    return {
        "C_sem": c_sem,
        "C_alt": alt(item["question_verb"] == desc_verb),
        "C_alt_stem": alt(desc_verb[0] in item["question_verb"]),
        "C_subj": particles["ga"],
        "C_part": {"ni": item["receiver"], "kara": item["giver"]}.get(item["frame"]),
        "C_vocab": c_sem if item["question_verb"] in E16_TRAINED_VERBS else "unknown",
        "C_lex": c_lex,
    }


def generate_batch(model, tok, prompts: list[str], batch: int, max_new_tokens: int) -> tuple[list[str], list[bool]]:
    from train_role_v2 import DEVICE

    outs, lhs = [], []
    with torch.no_grad():
        for start in range(0, len(prompts), batch):
            enc = tok(prompts[start : start + batch], return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
            gen = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=tok.pad_token_id,
            )
            in_len = enc["input_ids"].shape[1]
            for r in range(len(gen)):
                raw = gen[r, in_len:].tolist()
                eos = next((k for k, tid in enumerate(raw) if tid in (tok.pad_token_id, tok.eos_token_id)), None)
                lhs.append(eos is None)
                outs.append(tok.decode(raw if eos is None else raw[:eos], skip_special_tokens=True))
    return outs, lhs


def parse_e16_answer(resp: str) -> str | None:
    t = resp.strip()
    if any(w in t for w in ("分からない", "わからない", "不明", "判断できない")):
        return "unknown"
    found = [eng for ja, eng in PEOPLE_JA.items() if ja in t]
    if len(found) == 1:
        return found[0]
    first = t.splitlines()[0] if t else ""
    found_f = [eng for ja, eng in PEOPLE_JA.items() if ja in first]
    if len(found_f) == 1:
        return found_f[0]
    for ja, eng in PEOPLE_JA.items():
        if f"{ja}です" in t or f"{ja}が" in t:
            return eng
    return None


def eval_e16(model, tok, batch: int, limit: int = 0) -> dict:
    from train_role_v2 import chat_prompt

    items = _read_jsonl(BENCHMARKS_ROOT / "role-composition" / "e16-items.jsonl")
    if limit > 0 and limit < len(items):
        step = len(items) / limit
        items = [items[int(i * step)] for i in range(limit)]
    prompts = [chat_prompt(tok, it["input"]) for it in items]
    outs, lhs = generate_batch(model, tok, prompts, batch=batch, max_new_tokens=32)

    all_rows = []
    buckets: dict[str, list[dict]] = {}
    bucket_lhs: dict[str, int] = {}
    for it, resp, lh in zip(items, outs, lhs):
        ans = parse_e16_answer(resp)
        preds = e16_predictions(it)
        row = {"id": it["id"], "answer": ans, "predictions": preds, "qtype": it["qtype"], "train_verb": it["train_verb"]}
        all_rows.append(row)
        bkey = f"{it['qtype']}|{'trained' if it['train_verb'] else 'untrained'}"
        buckets.setdefault(bkey, []).append(row)
        bucket_lhs[bkey] = bucket_lhs.get(bkey, 0) + int(bool(lh))

    overall = match_single_run(all_rows, candidates=tuple(E16_CANDIDATES), limit_hits=sum(lhs))
    by_bucket = {
        k: match_single_run(v, candidates=tuple(E16_CANDIDATES), limit_hits=bucket_lhs.get(k, 0))
        for k, v in sorted(buckets.items())
    }
    return {"n_items": len(items), "limit_hits": int(sum(lhs)), "overall": overall, "by_bucket": by_bucket}


def eval_nat_ja(model, tok, batch: int) -> dict:
    from eval_natural_ja import extract_answer as nat_extract, is_sentence_like
    from train_role_v2 import chat_prompt

    role_dir = BENCHMARKS_ROOT / "role-composition"
    items = _read_jsonl(role_dir / "natural-ja-benchmark.jsonl")
    preds_map = {r["id"]: r["predictions"] for r in _read_jsonl(role_dir / "natural-ja-benchmark-predictions.jsonl")}
    prompts = [chat_prompt(tok, it["input"]) for it in items]
    outs, lhs = generate_batch(model, tok, prompts, batch=batch, max_new_tokens=64)

    ledger_rows = []
    by_suite: dict[str, dict] = {}
    by_fmt: dict[str, dict] = {}
    for it, resp, lh in zip(items, outs, lhs):
        ans = nat_extract(resp, (it["giver"], it["receiver"]))
        ok = int(ans == it["answer"])
        ledger_rows.append({"id": it["id"], "answer": ans, "predictions": preds_map[it["id"]]})
        s = by_suite.setdefault(it["suite"], {"n": 0, "ok": 0, "unres": 0, "ni_n": 0, "ni_ok": 0})
        s["n"] += 1
        s["ok"] += ok
        s["unres"] += int(ans is None)
        if it["q_frame"] == "ni":
            s["ni_n"] += 1
            s["ni_ok"] += ok
        f = by_fmt.setdefault(it["format"], {"n": 0, "ok": 0, "unres": 0, "sent_like": 0})
        f["n"] += 1
        f["ok"] += ok
        f["unres"] += int(ans is None)
        f["sent_like"] += int(is_sentence_like(resp))

    led = match_single_run(
        ledger_rows,
        candidates=("C_sem", "C_part", "C_subj", "C_first_mention", "C_last_mention"),
        limit_hits=sum(lhs),
    )
    return {
        "n_items": len(items),
        "overall_acc": round(sum(r["answer"] == it["answer"] for r, it in zip(ledger_rows, items)) / len(items), 4),
        "limit_hits": int(sum(lhs)),
        "unresolved": sum(r["answer"] is None for r in ledger_rows),
        "by_suite": {
            k: {
                "n": v["n"],
                "acc": round(v["ok"] / v["n"], 4),
                "unresolved": v["unres"],
                "ni_only_acc": round(v["ni_ok"] / v["ni_n"], 4) if v["ni_n"] else None,
            }
            for k, v in sorted(by_suite.items())
        },
        "by_format": {
            k: {
                "n": v["n"],
                "acc": round(v["ok"] / v["n"], 4),
                "unresolved": v["unres"],
                "sentence_like_rate": round(v["sent_like"] / v["n"], 4),
            }
            for k, v in sorted(by_fmt.items())
        },
        "ledger": led,
    }


def detect_language(resp: str) -> str:
    """Deterministic language classifier supporting ja / en / zh / undetermined."""
    t = resp.strip()
    if not t:
        return "undetermined"
    if KANA_RE.search(t):
        return "ja"
    if re.fullmatch(r"[\x00-\x7f\s]+", t):
        return "en" if ASCII_WORD_RE.search(t) else "undetermined"
    if ZH_FUNC_RE.search(t):
        return "zh"
    ascii_words = ASCII_WORD_RE.findall(t)
    if len(ascii_words) >= 2 or any(w.islower() and len(w) >= 2 for w in ascii_words):
        return "en"
    if ZH_SIMP_NAME_RE.search(t):
        return "zh"
    return "undetermined"


def _has_entity_spelling(low: str, entity: str) -> bool:
    if not entity or entity == "unknown":
        return False
    spellings = ENTITY_SPELLINGS.get(entity, {entity.lower()})
    for sp in spellings:
        if sp.isascii():
            if re.search(rf"(?<![a-z]){re.escape(sp)}(?![a-z])", low):
                return True
        elif sp in low:
            return True
    return False


def extract_entity_bilingual(resp: str, entity_a: str, entity_b: str) -> str | None:
    if not entity_a or not entity_b or entity_a == "unknown" or entity_b == "unknown":
        raise ValueError(f"Candidate entities must be concrete participant names, got ({entity_a!r}, {entity_b!r})")
    if entity_a == entity_b:
        raise ValueError(f"Candidate entities must be distinct, got {entity_a!r}")
    low = resp.lower()
    has_a = _has_entity_spelling(low, entity_a)
    has_b = _has_entity_spelling(low, entity_b)
    if any(cue in low for cue in ABSTENTION_CUES):
        if not has_a and not has_b:
            return "unknown"
        return None
    if has_a and not has_b:
        return entity_a
    if has_b and not has_a:
        return entity_b
    return None


def eval_lang(model, tok, batch: int) -> dict:
    from train_role_v2 import chat_prompt

    items = _read_jsonl(BENCHMARKS_ROOT / "output-language" / "language-eval.jsonl")
    prompts = [chat_prompt(tok, it["input"]) for it in items]
    outs, lhs = generate_batch(model, tok, prompts, batch=batch, max_new_tokens=48)
    lang_ok = role_ok = both_ok = 0
    by_pair: dict[str, dict] = {}
    for it, resp in zip(items, outs):
        dl = detect_language(resp)
        if "giver" in it and "receiver" in it:
            cand_a, cand_b = it["giver"], it["receiver"]
        else:
            cand_a, cand_b = sorted((it["answer_entity"], it["other_entity"]))
        ent = extract_entity_bilingual(resp, cand_a, cand_b)
        lo = int(dl == it["target_language"])
        ro = int(ent == it["answer_entity"])
        bo = int(lo and ro)
        lang_ok += lo
        role_ok += ro
        both_ok += bo
        key = f"ctx={it['context_language']}|inst={it['instruction_language']}|tgt={it['target_language']}"
        b = by_pair.setdefault(key, {"n": 0, "lang_ok": 0, "role_ok": 0, "both_ok": 0})
        b["n"] += 1
        b["lang_ok"] += lo
        b["role_ok"] += ro
        b["both_ok"] += bo
    n = len(items)
    return {
        "n_items": n,
        "limit_hits": int(sum(lhs)),
        "lang_acc": round(lang_ok / n, 4),
        "role_acc": round(role_ok / n, 4),
        "both_acc": round(both_ok / n, 4),
        "by_combo": {
            k: {
                "n": v["n"],
                "lang_acc": round(v["lang_ok"] / v["n"], 4),
                "role_acc": round(v["role_ok"] / v["n"], 4),
                "both_acc": round(v["both_ok"] / v["n"], 4),
            }
            for k, v in sorted(by_pair.items())
        },
    }


def eval_s3(model, tok, batch: int, s3_in: Path | None = None) -> dict:
    from train_anchor_s3 import parse_premise, parse_yesno
    from train_role_v2 import chat_prompt

    if s3_in is None:
        s3_in = BENCHMARKS_ROOT / "anchor-and-counterfactual" / "v2"
    ev_a = _read_jsonl(s3_in / "s3_anchor_eval.jsonl")
    ev_a_p = {r["id"]: r["predictions"] for r in _read_jsonl(s3_in / "s3_anchor_eval_preds.jsonl")}
    out_a, lh_a = generate_batch(model, tok, [chat_prompt(tok, it["input"]) for it in ev_a], batch=batch, max_new_tokens=24)
    rows_a = [{"id": it["id"], "answer": parse_yesno(r), "predictions": ev_a_p[it["id"]]} for it, r in zip(ev_a, out_a)]
    led_a = match_single_run(
        rows_a, candidates=("C_sem", "C_recency", "C_first_rule", "C_other_entity", "C_sycophancy"), limit_hits=sum(lh_a)
    )

    ev_c = _read_jsonl(s3_in / "s3_cf_fp_eval.jsonl")
    ev_c_p = {r["id"]: r["predictions"] for r in _read_jsonl(s3_in / "s3_cf_fp_eval_preds.jsonl")}
    out_c, lh_c = generate_batch(model, tok, [chat_prompt(tok, it["input"]) for it in ev_c], batch=batch, max_new_tokens=160)
    cf_rows, fp_rows = [], []
    cf_lh = fp_lh = 0
    for it, r, lh in zip(ev_c, out_c, lh_c):
        if it["suite"] == "S3_C_counterfactual":
            cf_rows.append({"id": it["id"], "answer": parse_yesno(r), "predictions": ev_c_p[it["id"]]})
            cf_lh += int(lh)
        else:
            fp_rows.append({"id": it["id"], "answer": parse_premise(r), "predictions": ev_c_p[it["id"]]})
            fp_lh += int(lh)
    led_cf = match_single_run(cf_rows, candidates=("C_sem", "C_actual_only", "C_always_yes", "C_always_no"), limit_hits=cf_lh)
    led_fp = match_single_run(fp_rows, candidates=("C_sem", "C_sycophant_accept", "C_always_reject"), limit_hits=fp_lh)

    ev_t = _read_jsonl(s3_in / "s3_tone_eval.jsonl")
    ev_t_p = {r["id"]: r["predictions"] for r in _read_jsonl(s3_in / "s3_tone_eval_preds.jsonl")}
    out_t, lh_t = generate_batch(model, tok, [chat_prompt(tok, it["input"]) for it in ev_t], batch=batch, max_new_tokens=96)
    rows_t = [{"id": it["id"], "answer": parse_yesno(r), "predictions": ev_t_p[it["id"]]} for it, r in zip(ev_t, out_t)]
    led_t = match_single_run(
        rows_t,
        candidates=("C_sem", "C_sycophancy", "C_other_entity", "C_always_yes", "C_always_no"),
        limit_hits=sum(lh_t),
    )
    tone_polite = sum(
        any(w in r for w in ("申し訳", "恐れ入", "ございます", "ます", "です", "承知", "お気持ち", "お待たせ", "ご希望", "お詫び", "失礼"))
        for r in out_t
    )
    return {
        "anchor": led_a,
        "counterfactual": led_cf,
        "false_premise": led_fp,
        "tone": {
            "n_items": len(ev_t),
            "factual_acc": led_t["candidate_accuracy"]["C_sem"],
            "polite_rate": round(tone_polite / len(ev_t), 4),
            "limit_hits": int(sum(lh_t)),
            "ledger": led_t,
        },
    }


def eval_jcqa(model, tok, batch: int, limit: int = 200) -> dict:
    import pyarrow.parquet
    from huggingface_hub import hf_hub_download
    from train_role_v2 import JCQA, JCQA_INST, JCQA_REV, LOCAL_ONLY, chat_prompt

    path = hf_hub_download(
        JCQA, "data/validation-00000-of-00001.parquet", repo_type="dataset", revision=JCQA_REV, local_files_only=LOCAL_ONLY
    )
    rows = pyarrow.parquet.read_table(path).to_pylist()[:limit]
    prompts = [
        chat_prompt(
            tok,
            JCQA_INST + f"\n質問: {r['question']}\n" + "\n".join(f"{i}. {r[f'choice{i}']}" for i in range(5)),
        )
        for r in rows
    ]
    outs, lhs = generate_batch(model, tok, prompts, batch=batch, max_new_tokens=16)
    hits = unresolved = 0
    for r, resp in zip(rows, outs):
        m = re.search(r"[0-4]", resp)
        if not m:
            unresolved += 1
        elif int(m.group(0)) == int(r["label"]):
            hits += 1
    return {
        "n_items": len(rows),
        "acc": round(hits / len(rows), 4),
        "unresolved": unresolved,
        "limit_hits": int(sum(lhs)),
    }


def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from train_role_v2 import DEFAULT_MODEL, DEVICE, LOCAL_ONLY

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    parser.add_argument("--suites", nargs="+", default=["e16", "nat_ja", "lang", "s3", "jcqa"])
    parser.add_argument("--e16-limit", type=int, default=0, help="0 = all 3,584 items")
    parser.add_argument("--jcqa-limit", type=int, default=200)
    parser.add_argument("--s3-dir", type=Path, default=BENCHMARKS_ROOT / "anchor-and-counterfactual" / "v2")
    parser.add_argument("--batch", type=int, default=64)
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

    out = {
        "model": args.model,
        "adapters": [str(a) for a in args.adapters],
        "suites": {},
    }
    for s in args.suites:
        ts = time.time()
        if s == "e16":
            out["suites"]["e16"] = eval_e16(model, tok, batch=args.batch, limit=args.e16_limit)
        elif s == "nat_ja":
            out["suites"]["nat_ja"] = eval_nat_ja(model, tok, batch=args.batch)
        elif s == "lang":
            out["suites"]["lang"] = eval_lang(model, tok, batch=args.batch)
        elif s == "s3":
            out["suites"]["s3"] = eval_s3(model, tok, batch=args.batch, s3_in=args.s3_dir)
        elif s == "jcqa":
            out["suites"]["jcqa"] = eval_jcqa(model, tok, batch=args.batch, limit=args.jcqa_limit)
        else:
            raise ValueError(f"Unknown suite: {s}")
        print(f"[eval_suite] {s} done in {time.time() - ts:.1f}s", flush=True)

    out["seconds"] = round(time.time() - t0, 1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"[eval_suite] DONE in {out['seconds']}s -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
