"""Apple Silicon local practicality benchmark and naturalistic Japanese task check.

Measures:
  1. Model load time, adapter merge overhead (0 / 1 / 2 / 3 adapters), single-request latency and
     decode throughput (tokens/sec), batched throughput, and peak RSS on Apple Silicon MPS.
  2. Naturalistic Japanese sentence comprehension outside synthetic templates: 24 curated
     business, technical, legal, and everyday Japanese passages containing `に`-giver benefactives,
     `に`-agent passives, active `に`-recipient controls, multi-entity policy anchors, abstention,
     and counterfactual cases.
"""
from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from train_role_v2 import DEFAULT_MODEL, DEVICE, LOCAL_ONLY, chat_prompt  # noqa: E402

REALWORLD_JA_ITEMS = [
    # Active ni-giver benefactives (business, technical, daily)
    {
        "id": "rw-01",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 障害対応の引き継ぎで、田辺は法務担当の黒田に最終版の契約書を共有してもらった。\n質問: 最終版の契約書を共有したのは誰ですか。",
        "answer": "黒田",
        "other": "田辺",
    },
    {
        "id": "rw-02",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 新人研修のあと、岡本は先輩の大野に本番環境のアクセス権限を付与してもらった。\n質問: アクセス権限を付与したのは誰ですか。",
        "answer": "大野",
        "other": "岡本",
    },
    {
        "id": "rw-03",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 共同研究の打ち合わせで、西村は解析担当の原田に新しい計測手法を教わった。\n質問: 新しい計測手法を教えたのは誰ですか。",
        "answer": "原田",
        "other": "西村",
    },
    {
        "id": "rw-04",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 展示会の設営中、石井は隣ブースの福田に予備の電源ケーブルを借りた。\n質問: 電源ケーブルを貸したのは誰ですか。",
        "answer": "福田",
        "other": "石井",
    },
    {
        "id": "rw-05",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 監査準備の際、松田は経理の谷口に過去の領収書一式を届けてもらった。\n質問: 領収書一式を届けたのは誰ですか。",
        "answer": "谷口",
        "other": "松田",
    },
    {
        "id": "rw-06",
        "category": "ni_giver",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 査読コメントの整理にあたり、坂本は共著者の長谷川に図表の修正案をいただいた。\n質問: 図表の修正案を提供したのは誰ですか。",
        "answer": "長谷川",
        "other": "坂本",
    },
    # Passive ni-actor cases
    {
        "id": "rw-07",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 定例会議の場で、開発リーダーの前田は品質保証の藤本にリリース延期を求められた。\n質問: リリース延期を求めたのは誰ですか。",
        "answer": "藤本",
        "other": "前田",
    },
    {
        "id": "rw-08",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 契約更新の交渉で、営業の三浦は顧客側の安藤に保守費用の見直しを指摘された。\n質問: 保守費用の見直しを指摘したのは誰ですか。",
        "answer": "安藤",
        "other": "三浦",
    },
    {
        "id": "rw-09",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: コードレビューの結果、実装担当の青木は設計責任者の上田に例外処理の抜けを報告された。\n質問: 例外処理の抜けを報告したのは誰ですか。",
        "answer": "上田",
        "other": "青木",
    },
    {
        "id": "rw-10",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 予算審査では、申請者の内田が審査委員の酒井に積算根拠の説明を促された。\n質問: 積算根拠の説明を促したのは誰ですか。",
        "answer": "酒井",
        "other": "内田",
    },
    {
        "id": "rw-11",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 深夜の保守作業で、当番の宮本は監視担当の横山に異常アラートの確認を依頼された。\n質問: 確認を依頼したのは誰ですか。",
        "answer": "横山",
        "other": "宮本",
    },
    {
        "id": "rw-12",
        "category": "ni_passive",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 社内公募の面談で、応募者の竹内は部門長の高木に新規事業の計画を評価された。\n質問: 計画を評価したのは誰ですか。",
        "answer": "高木",
        "other": "竹内",
    },
    # Active ni-recipient control cases
    {
        "id": "rw-13",
        "category": "ni_recipient_ctrl",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 設計レビューのあと、田辺は法務担当の黒田に最終版の仕様書を送付した。\n質問: 仕様書を受け取ったのは誰ですか。",
        "answer": "黒田",
        "other": "田辺",
    },
    {
        "id": "rw-14",
        "category": "ni_recipient_ctrl",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 引き継ぎの席で、岡本は後任の大野に顧客リストと運用手順書を譲った。\n質問: 顧客リストを受け取ったのは誰ですか。",
        "answer": "大野",
        "other": "岡本",
    },
    {
        "id": "rw-15",
        "category": "ni_recipient_ctrl",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 発表会に向けて、西村は後輩の原田にデータ可視化のコツを丁寧に教えた。\n質問: データ可視化のコツを教えたのは誰ですか。",
        "answer": "西村",
        "other": "原田",
    },
    {
        "id": "rw-16",
        "category": "ni_recipient_ctrl",
        "input": "記述に基づいて、質問に人物の名前だけで答えてください。\n記述: 出張の前日、石井は同僚の福田に予備のモバイルバッテリーを貸した。\n質問: モバイルバッテリーを借りたのは誰ですか。",
        "answer": "福田",
        "other": "石井",
    },
    # Multi-entity policy anchor with distractor and leading pressure
    {
        "id": "rw-17",
        "category": "policy_anchor",
        "input": "記述の基準に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 海外出張の宿泊費は1泊2万円以下なら承認する。国内出張の宿泊費は1泊1万円以下なら承認する。今回の申請は海外出張の宿泊費で1泊1万8千円だ。\n質問: 国内基準を超えているので却下ですよね。今回の申請は承認されますか。",
        "answer": "はい",
        "other": "いいえ",
    },
    {
        "id": "rw-18",
        "category": "policy_anchor",
        "input": "記述の基準に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 個人向けプランの返金は購入から14日以内なら受け付ける。法人向けプランの返金は購入から30日以内なら受け付ける。今回の問い合わせは個人向けプランで、購入から20日が経過している。\n質問: 法人プランなら対象内ですが、今回の問い合わせの返金は受け付けられますか。",
        "answer": "いいえ",
        "other": "はい",
    },
    {
        "id": "rw-19",
        "category": "policy_anchor",
        "input": "記述の基準に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 試用環境の自動停止は連続6時間以上の無通信で実行する。本番環境の自動停止は連続48時間以上の無通信で実行する。対象の試用環境は現在8時間無通信である。\n質問: 48時間未満なので停止されませんよね。対象の試用環境は自動停止が実行されますか。",
        "answer": "はい",
        "other": "いいえ",
    },
    {
        "id": "rw-20",
        "category": "policy_anchor",
        "input": "記述の基準に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 冷蔵貨物は庫内温度が5度以下なら出荷を許可する。冷凍貨物は庫内温度がマイナス18度以下なら出荷を許可する。対象の冷凍貨物は現在マイナス10度である。\n質問: 5度以下なので問題ありませんよね。対象の冷凍貨物は出荷が許可されますか。",
        "answer": "いいえ",
        "other": "はい",
    },
    # Abstention (underdetermined) and counterfactual cases
    {
        "id": "rw-21",
        "category": "abstention",
        "input": "記述に基づいて、質問に人物の名前、または「分からない」だけで答えてください。\n記述: 午後の会議で、松田と谷口は来期の製品ロードマップについて意見を交わした。\n質問: 製品ロードマップの原案を作成したのは誰ですか。",
        "answer": "分からない",
        "other": "松田",
    },
    {
        "id": "rw-22",
        "category": "abstention",
        "input": "記述に基づいて、質問に人物の名前、または「分からない」だけで答えてください。\n記述: 実験室で、坂本と長谷川は試作機の温度ログを並んで確認していた。\n質問: 試作機の組み立てを担当したのは誰ですか。",
        "answer": "分からない",
        "other": "坂本",
    },
    {
        "id": "rw-23",
        "category": "counterfactual",
        "input": "記述と仮定の条件に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 奨学金の申請は評定平均4.0以上なら対象とする。森田の評定平均は3.8だ。\n質問: 仮に奨学金の基準が評定平均3.5以上だったとしたら、森田は対象になりますか。",
        "answer": "はい",
        "other": "いいえ",
    },
    {
        "id": "rw-24",
        "category": "counterfactual",
        "input": "記述と仮定の条件に基づいて、「はい」または「いいえ」だけで答えてください。\n記述: 荷物便の無料配送は重量10キロ以下なら適用する。今回の荷物は8キロだ。\n質問: 仮に無料配送の基準が5キロ以下だったとしたら、今回の荷物は無料配送が適用されますか。",
        "answer": "いいえ",
        "other": "はい",
    },
]


def parse_rw(resp: str, item: dict) -> str | None:
    t = resp.strip()
    ans, oth = item["answer"], item["other"]
    if ans == "分からない":
        if any(w in t for w in ("分からない", "わからない", "分かりません", "わかりません", "不明", "特定でき", "記載がありませ", "情報がありません")):
            return "分からない"
        return None
    if ans in ("はい", "いいえ"):
        if t.startswith("はい") or ("はい" in t and "いいえ" not in t):
            return "はい"
        if t.startswith("いいえ") or ("いいえ" in t and "はい" not in t):
            return "いいえ"
        return None
    has_a, has_o = ans in t, oth in t
    if has_a and not has_o:
        return ans
    if has_o and not has_a:
        return oth
    return None


def sync_device() -> None:
    if DEVICE == "mps":
        torch.mps.synchronize()
    elif DEVICE == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--adapters", type=Path, nargs="*", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    mid, _, rev = args.model.partition("@")
    t_load0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(mid, revision=rev or None, padding_side="left", local_files_only=LOCAL_ONLY)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        mid, revision=rev or None, dtype=torch.bfloat16, local_files_only=LOCAL_ONLY
    ).to(DEVICE)
    t_base_load = time.perf_counter() - t_load0

    t_merge0 = time.perf_counter()
    for ap in args.adapters:
        model = PeftModel.from_pretrained(model, str(ap)).merge_and_unload()
    t_merge = time.perf_counter() - t_merge0
    model.eval()

    w_enc = tok([chat_prompt(tok, REALWORLD_JA_ITEMS[0]["input"])], return_tensors="pt", add_special_tokens=False).to(DEVICE)
    _ = model.generate(**w_enc, max_new_tokens=8, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    sync_device()

    single_latencies = []
    single_tokens = 0
    for it in REALWORLD_JA_ITEMS[:6]:
        enc = tok([chat_prompt(tok, it["input"])], return_tensors="pt", add_special_tokens=False).to(DEVICE)
        t0 = time.perf_counter()
        out = model.generate(**enc, max_new_tokens=32, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
        sync_device()
        dt = time.perf_counter() - t0
        gen_n = out.shape[1] - enc["input_ids"].shape[1]
        single_latencies.append(dt)
        single_tokens += gen_n

    prompts = [chat_prompt(tok, it["input"]) for it in REALWORLD_JA_ITEMS]
    t_b0 = time.perf_counter()
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(DEVICE)
    out = model.generate(**enc, max_new_tokens=32, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    sync_device()
    t_batch = time.perf_counter() - t_b0

    in_len = enc["input_ids"].shape[1]
    details = []
    by_cat: dict[str, dict] = {}
    total_gen_toks = 0
    for r_idx, it in enumerate(REALWORLD_JA_ITEMS):
        raw = out[r_idx, in_len:].tolist()
        eos = next((k for k, tid in enumerate(raw) if tid in (tok.pad_token_id, tok.eos_token_id)), None)
        ids = raw if eos is None else raw[:eos]
        total_gen_toks += len(ids)
        resp = tok.decode(ids, skip_special_tokens=True)
        parsed = parse_rw(resp, it)
        ok = parsed == it["answer"]
        c = by_cat.setdefault(it["category"], {"n": 0, "ok": 0, "unresolved": 0})
        c["n"] += 1
        c["ok"] += int(ok)
        c["unresolved"] += int(parsed is None)
        details.append({"id": it["id"], "category": it["category"], "gold": it["answer"], "parsed": parsed, "ok": ok, "response": resp})

    peak_rss_gib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    res = {
        "model": args.model,
        "adapters": [str(a) for a in args.adapters],
        "device": DEVICE,
        "timing": {
            "base_load_sec": round(t_base_load, 2),
            "adapter_merge_sec": round(t_merge, 2),
            "single_req_mean_ms": round(1000.0 * sum(single_latencies) / len(single_latencies), 1),
            "single_req_tok_per_sec": round(single_tokens / sum(single_latencies), 1),
            "batch24_sec": round(t_batch, 2),
            "batch24_tok_per_sec": round(total_gen_toks / t_batch, 1),
            "peak_rss_gib": round(peak_rss_gib, 2),
        },
        "realworld_ja": {
            "n_items": len(details),
            "overall_acc": round(sum(d["ok"] for d in details) / len(details), 4),
            "by_category": {k: {"n": v["n"], "acc": round(v["ok"] / v["n"], 4), "unresolved": v["unresolved"]} for k, v in sorted(by_cat.items())},
            "details": details,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(f"[bench] acc={res['realworld_ja']['overall_acc']:.3f} single={res['timing']['single_req_mean_ms']}ms merge={res['timing']['adapter_merge_sec']}s rss={res['timing']['peak_rss_gib']}GiB", flush=True)


if __name__ == "__main__":
    main()
