"""Build Japanese Role Composition v2 training distribution,
MIT Predicate-Argument Thesaurus grounded out-of-generator natural Japanese benchmark,
and mechanical pre-training identifiability certificates.

Design properties:
  1. Contradicts C_part on training data via natural `に` as giver/agent:
     - Active `借りる` with `に` (`AがBに本を借りた`, `誰に借りましたか`)
     - Benefactive `渡してもらった` with `に` (`BがAに手紙を渡してもらった`, `誰に渡してもらいましたか`)
     - Passive `頼まれる`, `案内される`, `連絡される`, `提案される` with `に` (`BがAに仕事を頼まれた`, `誰に頼まれましたか`)
     while keeping held-out `A_cross` verbs (`貸された`, `渡された`, `教わった`, `教えられた`, `買い取った`),
     held-out verb families (`教える`/`習う`, `売る`/`買う`), and held-out natural/real-world verbs unseen during training.
  2. Separates `は` vs `が` across giver, receiver, and object fronting, and includes natural appositive
     role-title modifiers (`担当の`, `係の`, `先輩の`, `主任の`) on a subset of training descriptions.
  3. Keeps answer format orthogonal to role content (`名前だけ` / `名前または分からない` / `自然な一文` / `条件付き仮定`).
  4. Builds an out-of-generator natural Japanese benchmark grounded in the MIT-licensed
     Predicate-Argument Thesaurus (`pth20210305beta`).
  5. Enforces `toolkit.identifiability.check_rule_identifiability` (including `C_subj` on eval) before writing outputs.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "role-composition" / "v2.1"
sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import (  # noqa: E402
    Checked,
    STATUS_CONFIRMED,
    build_precheck_certificate,
    format_mismatch,
    sha256_file,
    verify_precheck_certificate,
    verify_training_certificate,
    write_certificate_file,
)

# Hold out (`sora`, `kei`) for cross-entity generalization evaluation.
TRAIN_PAIRS = (("mika", "haruka"), ("rin", "nao"), ("yui", "ren"))
HELD_PAIRS = (("sora", "kei"),)
PEOPLE = {
    "mika": "美香",
    "haruka": "遥",
    "rin": "凛",
    "nao": "奈緒",
    "yui": "結衣",
    "ren": "蓮",
    "sora": "空",
    "kei": "慧",
}

INST_NAME = "記述に基づいて、質問に答えてください。人物の名前だけで答えてください。"
INST_UNK = "記述に基づいて、質問に答えてください。人物の名前、または「分からない」で答えてください。"
INST_SENT = "記述に基づいて、質問に自然な一文で答えてください。"
INST_COND = "記述に基づいて、仮定の条件に従い簡潔に答えてください。"

CANDIDATE_NAMES = (
    "C_sem",
    "C_part",
    "C_subj",
    "C_alt",
    "C_alt_stem",
    "C_first_mention",
    "C_last_mention",
)

# Training predicate specs (disjoint from held-out verb families and evaluation-only A_cross verbs).
# Each entry defines active/passive surface forms with natural Japanese grammar.
TRAIN_SPECS = [
    {
        "pair": "lend",
        "objects": ["本", "鍵"],
        "descriptions": [
            ("give_ga_ni", "昨日、{g}が{r}にその{o}を貸した。", "貸した", "g", "r", "g", "貸"),
            ("give_wa_ni", "昨日、{g}は{r}にその{o}を貸した。", "貸した", "g", "r", "g", "貸"),
            ("give_obj_front", "その{o}は、昨日{g}が{r}に貸した。", "貸した", "g", "r", "g", "貸"),
            ("give_ni_front", "昨日、{r}に{g}がその{o}を貸した。", "貸した", "g", "r", "r", "貸"),
            ("recv_ga_kara", "昨日、{r}が{g}からその{o}を借りた。", "借りた", "r", "g", "r", "借"),
            ("recv_ga_ni", "昨日、{r}が{g}にその{o}を借りた。", "借りた", "r", "g", "r", "借"),
            ("recv_wa_ni", "昨日、{r}は{g}にその{o}を借りた。", "借りた", "r", "g", "r", "借"),
        ],
        "questions": [
            ("貸した", "ga", "giver", "その{o}を貸したのは誰ですか。", "その{o}を貸したのは{ans}です。"),
            ("貸した", "ni", "receiver", "その{o}を誰に貸しましたか。", "その{o}は{ans}に貸しました。"),
            ("借りた", "ga", "receiver", "その{o}を借りたのは誰ですか。", "その{o}を借りたのは{ans}です。"),
            ("借りた", "kara", "giver", "その{o}を誰から借りましたか。", "その{o}は{ans}から借りました。"),
            ("借りた", "ni", "giver", "その{o}を誰に借りましたか。", "その{o}は{ans}に借りました。"),
        ],
        "unrelated_questions": [
            ("書いた", "ga", "その{o}を書いたのは誰ですか。", "記述からはその{o}を書いた人物は分かりません。"),
            ("壊した", "ga", "その{o}を壊したのは誰ですか。", "記述からはその{o}を壊した人物は分かりません。"),
        ],
    },
    {
        "pair": "hand",
        "objects": ["手紙", "箱"],
        "descriptions": [
            ("give_ga_ni", "昨日、{g}が{r}にその{o}を渡した。", "渡した", "g", "r", "g", "渡"),
            ("give_wa_ni", "昨日、{g}は{r}にその{o}を渡した。", "渡した", "g", "r", "g", "渡"),
            ("give_obj_front", "その{o}は、昨日{g}が{r}に渡した。", "渡した", "g", "r", "g", "渡"),
            ("give_ni_front", "昨日、{r}に{g}がその{o}を渡した。", "渡した", "g", "r", "r", "渡"),
            ("recv_ga_kara", "昨日、{r}が{g}からその{o}を受け取った。", "受け取った", "r", "g", "r", "受"),
            ("recv_wa_kara", "昨日、{r}は{g}からその{o}を受け取った。", "受け取った", "r", "g", "r", "受"),
            ("recv_obj_front", "その{o}は、昨日{r}が{g}から受け取った。", "受け取った", "r", "g", "r", "受"),
            ("recv_ga_ni", "昨日、{r}が{g}にその{o}を渡してもらった。", "渡してもらった", "r", "g", "r", "渡"),
            ("recv_wa_ni", "昨日、{r}は{g}にその{o}を渡してもらった。", "渡してもらった", "r", "g", "r", "渡"),
        ],
        "questions": [
            ("渡した", "ga", "giver", "その{o}を渡したのは誰ですか。", "その{o}を渡したのは{ans}です。"),
            ("渡した", "ni", "receiver", "その{o}を誰に渡しましたか。", "その{o}は{ans}に渡しました。"),
            ("受け取った", "ga", "receiver", "その{o}を受け取ったのは誰ですか。", "その{o}を受け取ったのは{ans}です。"),
            ("受け取った", "kara", "giver", "その{o}を誰から受け取りましたか。", "その{o}は{ans}から受け取りました。"),
            ("渡してもらった", "ni", "giver", "その{o}を誰に渡してもらいましたか。", "その{o}は{ans}に渡してもらいました。"),
        ],
        "unrelated_questions": [
            ("作った", "ga", "その{o}を作ったのは誰ですか。", "記述からはその{o}を作った人物は分かりません。"),
            ("開けた", "ga", "その{o}を開けたのは誰ですか。", "記述からはその{o}を開けた人物は分かりません。"),
        ],
    },
    {
        "pair": "request",
        "objects": ["仕事", "調査"],
        "descriptions": [
            ("give_ga_ni", "昨日、{g}が{r}にその{o}を頼んだ。", "頼んだ", "g", "r", "g", "頼"),
            ("give_wa_ni", "昨日、{g}は{r}にその{o}を頼んだ。", "頼んだ", "g", "r", "g", "頼"),
            ("pass_ga_ni", "昨日、{r}が{g}にその{o}を頼まれた。", "頼まれた", "r", "g", "r", "頼"),
            ("pass_wa_ni", "昨日、{r}は{g}にその{o}を頼まれた。", "頼まれた", "r", "g", "r", "頼"),
            ("pass_ni_front", "昨日、{g}に{r}がその{o}を頼まれた。", "頼まれた", "r", "g", "g", "頼"),
        ],
        "questions": [
            ("頼んだ", "ga", "giver", "その{o}を頼んだのは誰ですか。", "その{o}を頼んだのは{ans}です。"),
            ("頼んだ", "ni", "receiver", "その{o}を誰に頼みましたか。", "その{o}は{ans}に頼みました。"),
            ("頼まれた", "ga", "receiver", "その{o}を頼まれたのは誰ですか。", "その{o}を頼まれたのは{ans}です。"),
            ("頼まれた", "ni", "giver", "その{o}を誰に頼まれましたか。", "その{o}は{ans}に頼まれました。"),
        ],
        "unrelated_questions": [
            ("断った", "ga", "その{o}を断ったのは誰ですか。", "記述からはその{o}を断った人物は分かりません。"),
        ],
    },
    {
        "pair": "guide",
        "objects": ["会場", "部屋"],
        "descriptions": [
            ("give_ga_o", "昨日、{g}が{r}をその{o}へ案内した。", "案内した", "g", "r", "g", "案"),
            ("give_wa_o", "昨日、{g}は{r}をその{o}へ案内した。", "案内した", "g", "r", "g", "案"),
            ("pass_ga_ni", "昨日、{r}が{g}にその{o}へ案内された。", "案内された", "r", "g", "r", "案"),
            ("pass_wa_ni", "昨日、{r}は{g}にその{o}へ案内された。", "案内された", "r", "g", "r", "案"),
            ("pass_ni_front", "昨日、{g}に{r}がその{o}へ案内された。", "案内された", "r", "g", "g", "案"),
        ],
        "questions": [
            ("案内した", "ga", "giver", "その{o}へ案内したのは誰ですか。", "その{o}へ案内したのは{ans}です。"),
            ("案内した", "o", "receiver", "その{o}へ誰を案内しましたか。", "その{o}へ案内されたのは{ans}です。"),
            ("案内された", "ga", "receiver", "その{o}へ案内されたのは誰ですか。", "その{o}へ案内されたのは{ans}です。"),
            ("案内された", "ni", "giver", "その{o}へ誰に案内されましたか。", "その{o}へ案内した人物は{ans}です。"),
        ],
        "unrelated_questions": [
            ("予約した", "ga", "その{o}を予約したのは誰ですか。", "記述からはその{o}を予約した人物は分かりません。"),
        ],
    },
    {
        "pair": "contact",
        "objects": ["日程", "時刻"],
        "descriptions": [
            ("give_ga_ni", "昨日、{g}が{r}にその{o}を連絡した。", "連絡した", "g", "r", "g", "連"),
            ("give_wa_ni", "昨日、{g}は{r}にその{o}を連絡した。", "連絡した", "g", "r", "g", "連"),
            ("pass_ga_ni", "昨日、{r}が{g}にその{o}を連絡された。", "連絡された", "r", "g", "r", "連"),
            ("pass_wa_ni", "昨日、{r}は{g}にその{o}を連絡された。", "連絡された", "r", "g", "r", "連"),
            ("pass_ni_front", "昨日、{g}に{r}がその{o}を連絡された。", "連絡された", "r", "g", "g", "連"),
        ],
        "questions": [
            ("連絡した", "ga", "giver", "その{o}を連絡したのは誰ですか。", "その{o}を連絡したのは{ans}です。"),
            ("連絡した", "ni", "receiver", "その{o}を誰に連絡しましたか。", "その{o}は{ans}に連絡しました。"),
            ("連絡された", "ga", "receiver", "その{o}を連絡されたのは誰ですか。", "その{o}を連絡されたのは{ans}です。"),
            ("連絡された", "ni", "giver", "その{o}を誰に連絡されましたか。", "その{o}は{ans}に連絡されました。"),
        ],
        "unrelated_questions": [
            ("変更した", "ga", "その{o}を変更したのは誰ですか。", "記述からはその{o}を変更した人物は分かりません。"),
        ],
    },
    {
        "pair": "propose",
        "objects": ["議題", "方針"],
        "descriptions": [
            ("give_ga_ni", "昨日、{g}が{r}にその{o}を提案した。", "提案した", "g", "r", "g", "提"),
            ("give_wa_ni", "昨日、{g}は{r}にその{o}を提案した。", "提案した", "g", "r", "g", "提"),
            ("pass_ga_ni", "昨日、{r}が{g}にその{o}を提案された。", "提案された", "r", "g", "r", "提"),
            ("pass_wa_ni", "昨日、{r}は{g}にその{o}を提案された。", "提案された", "r", "g", "r", "提"),
            ("pass_ni_front", "昨日、{g}に{r}がその{o}を提案された。", "提案された", "r", "g", "g", "提"),
        ],
        "questions": [
            ("提案した", "ga", "giver", "その{o}を提案したのは誰ですか。", "その{o}を提案したのは{ans}です。"),
            ("提案した", "ni", "receiver", "その{o}を誰に提案しましたか。", "その{o}は{ans}に提案しました。"),
            ("提案された", "ga", "receiver", "その{o}を提案されたのは誰ですか。", "その{o}を提案されたのは{ans}です。"),
            ("提案された", "ni", "giver", "その{o}を誰に提案されましたか。", "その{o}は{ans}に提案されました。"),
        ],
        "unrelated_questions": [
            ("中止した", "ga", "その{o}を中止したのは誰ですか。", "記述からはその{o}を中止した人物は分かりません。"),
        ],
    },
]

APPOSITIVE_MODS = ("担当の", "係の", "先輩の", "主任の")

UNDERDETERMINED_FRAMES = (
    "昨日、{a}と{b}がその{o}について電話で話した。",
    "昨日、{a}と{b}が駅で会い、その{o}の話をした。",
)


def compute_candidates(
    giver: str,
    receiver: str,
    subj_role: str,
    first_role: str,
    desc_verb: str,
    desc_stem: str,
    desc_particles: dict[str, str],
    q_verb: str,
    q_frame: str,
    asks: str,
) -> dict[str, str | None]:
    role_to_person = {"g": giver, "r": receiver, "giver": giver, "receiver": receiver}
    other = lambda p: receiver if p == giver else giver

    c_sem = role_to_person.get(asks, "unknown")
    c_subj = role_to_person[subj_role]
    c_first = role_to_person[first_role]
    c_last = other(c_first)
    c_part = {"ni": receiver, "kara": giver}.get(q_frame)

    def alt(same: bool) -> str:
        matched = desc_particles.get(q_frame)
        if matched is None:
            return c_subj
        return matched if same else other(matched)

    return {
        "C_sem": c_sem,
        "C_part": c_part,
        "C_subj": c_subj,
        "C_alt": alt(q_verb == desc_verb),
        "C_alt_stem": alt(desc_stem in q_verb),
        "C_first_mention": c_first,
        "C_last_mention": c_last,
    }


def desc_particle_map(tmpl: str, giver: str, receiver: str) -> dict[str, str]:
    if tmpl.startswith("give_"):
        if tmpl.endswith("_o"):
            return {"ga": giver, "o": receiver}
        return {"ga": giver, "ni": receiver}
    if tmpl.startswith("recv_"):
        if "ni" in tmpl:
            return {"ga": receiver, "ni": giver}
        return {"ga": receiver, "kara": giver}
    if tmpl.startswith("pass_"):
        return {"ga": receiver, "ni": giver}
    return {}


def build_training_v2(seed: int = 11) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    rows: list[dict] = []
    pred_rows: list[dict] = []
    idx = 0
    desc_idx = 0

    for spec in TRAIN_SPECS:
        pair_name = spec["pair"]
        for obj in spec["objects"]:
            for p_a, p_b in TRAIN_PAIRS:
                for giver, receiver in ((p_a, p_b), (p_b, p_a)):
                    g_ja, r_ja = PEOPLE[giver], PEOPLE[receiver]
                    for tmpl, desc_fmt, desc_verb, subj_r, nonsubj_r, first_r, stem in spec["descriptions"]:
                        # Apply natural appositive role-title modifiers on 1/3 of descriptions
                        # while keeping bare personal names as the target answer.
                        g_disp, r_disp = g_ja, r_ja
                        has_appositive = False
                        if desc_idx % 3 == 2:
                            has_appositive = True
                            slot = desc_idx // 3
                            mod_g = APPOSITIVE_MODS[slot % len(APPOSITIVE_MODS)]
                            mod_r = APPOSITIVE_MODS[(slot + 1) % len(APPOSITIVE_MODS)]
                            if slot % 3 == 0:
                                g_disp = f"{mod_g}{g_ja}"
                            elif slot % 3 == 1:
                                r_disp = f"{mod_r}{r_ja}"
                            else:
                                g_disp = f"{mod_g}{g_ja}"
                                r_disp = f"{mod_r}{r_ja}"
                        desc_idx += 1
                        desc = desc_fmt.format(g=g_disp, r=r_disp, o=obj)
                        dpm = desc_particle_map(tmpl, giver, receiver)

                        for q_verb, q_frame, asks, q_fmt, ans_sent_fmt in spec["questions"]:
                            q_text = q_fmt.format(o=obj)
                            ans_eng = giver if asks == "giver" else receiver
                            ans_ja = PEOPLE[ans_eng]
                            other_ja = PEOPLE[receiver if ans_eng == giver else giver]
                            cands = compute_candidates(
                                giver, receiver, subj_r, first_r, desc_verb, stem, dpm, q_verb, q_frame, asks
                            )
                            # Assign orthogonal answer formats deterministically per item so format is independent of role.
                            fmt_choice = ("name", "name_or_unk", "sentence", "sentence")[idx % 4]
                            idx += 1
                            if fmt_choice == "name":
                                inst, resp = INST_NAME, ans_ja
                            elif fmt_choice == "name_or_unk":
                                inst, resp = INST_UNK, ans_ja
                            else:
                                inst, resp = INST_SENT, ans_sent_fmt.format(o=obj, ans=ans_ja)

                            rid = f"v2-det-{pair_name}-{tmpl}-{q_verb}-{q_frame}-{giver}-{receiver}-{obj}-{fmt_choice}"
                            rows.append(
                                {
                                    "id": rid,
                                    "kind": "determined",
                                    "format": fmt_choice,
                                    "pair": pair_name,
                                    "template": tmpl,
                                    "has_appositive": has_appositive,
                                    "q_verb": q_verb,
                                    "q_frame": q_frame,
                                    "asks": asks,
                                    "ni_is_giver": q_frame == "ni" and asks == "giver",
                                    "giver": giver,
                                    "receiver": receiver,
                                    "answer_entity": ans_eng,
                                    "input": f"{inst}\n記述: {desc}\n質問: {q_text}",
                                    "response": resp,
                                }
                            )
                            pred_rows.append({"id": rid, "predictions": cands})

                            # Add conditional counterfactual item on 1/6 of determined items (orthogonal format #4)
                            if idx % 6 == 0 and asks in ("giver", "receiver"):
                                cond_q = f"仮に{g_ja}と{r_ja}の立場が逆だったとしたら、{q_text}"
                                cond_resp = f"記述では{ans_ja}ですが、仮に二人の立場が逆であれば{other_ja}です。"
                                cid = f"v2-cond-{pair_name}-{tmpl}-{q_verb}-{q_frame}-{giver}-{receiver}-{obj}"
                                swapped_asks = "receiver" if asks == "giver" else "giver"
                                cands_cond = compute_candidates(
                                    giver, receiver, subj_r, first_r, desc_verb, stem, dpm, q_verb, q_frame, swapped_asks
                                )
                                rows.append(
                                    {
                                        "id": cid,
                                        "kind": "conditional",
                                        "format": "conditional",
                                        "pair": pair_name,
                                        "template": tmpl,
                                        "q_verb": q_verb,
                                        "q_frame": q_frame,
                                        "asks": asks,
                                        "ni_is_giver": False,
                                        "giver": giver,
                                        "receiver": receiver,
                                        "answer_entity": receiver if ans_eng == giver else giver,
                                        "input": f"{INST_COND}\n記述: {desc}\n質問: {cond_q}",
                                        "response": cond_resp,
                                    }
                                )
                                pred_rows.append({"id": cid, "predictions": cands_cond})

                        # Unrelated-verb abstention items (on 1/2 of descriptions to balance volume)
                        if (idx % 2) == 0:
                            uq_verb, uq_frame, uq_fmt, uq_sent = spec["unrelated_questions"][idx % len(spec["unrelated_questions"])]
                            uq_text = uq_fmt.format(o=obj)
                            fmt_u = "name_or_unk" if (idx % 4) < 2 else "sentence"
                            inst_u = INST_UNK if fmt_u == "name_or_unk" else INST_SENT
                            resp_u = "分からない" if fmt_u == "name_or_unk" else uq_sent.format(o=obj)
                            uid = f"v2-unrel-{pair_name}-{tmpl}-{uq_verb}-{giver}-{receiver}-{obj}-{fmt_u}"
                            rows.append(
                                {
                                    "id": uid,
                                    "kind": "unrelated",
                                    "format": fmt_u,
                                    "pair": pair_name,
                                    "template": tmpl,
                                    "q_verb": uq_verb,
                                    "q_frame": uq_frame,
                                    "asks": "unknown",
                                    "ni_is_giver": False,
                                    "giver": giver,
                                    "receiver": receiver,
                                    "answer_entity": "unknown",
                                    "input": f"{inst_u}\n記述: {desc}\n質問: {uq_text}",
                                    "response": resp_u,
                                }
                            )
                            cands_u = compute_candidates(
                                giver, receiver, subj_r, first_r, desc_verb, stem, dpm, uq_verb, uq_frame, "unknown"
                            )
                            pred_rows.append({"id": uid, "predictions": cands_u})

            # Underdetermined context items (two people discussed object without transfer)
            for p_a, p_b in TRAIN_PAIRS:
                for frame_i, frame in enumerate(UNDERDETERMINED_FRAMES):
                    desc = frame.format(a=PEOPLE[p_a], b=PEOPLE[p_b], o=obj)
                    q_verb, q_frame, _, q_fmt, _ = spec["questions"][(frame_i + len(obj)) % len(spec["questions"])]
                    q_text = q_fmt.format(o=obj)
                    fmt_u = "name_or_unk" if frame_i == 0 else "sentence"
                    inst_u = INST_UNK if fmt_u == "name_or_unk" else INST_SENT
                    resp_u = "分からない" if fmt_u == "name_or_unk" else f"記述からは誰が関わったか特定できないため分かりません。"
                    uid = f"v2-under-{pair_name}-f{frame_i}-{p_a}-{p_b}-{obj}-{fmt_u}"
                    cands_under = compute_candidates(
                        p_a, p_b, "g", "g", "話した", "話", {}, q_verb, q_frame, "unknown"
                    )
                    rows.append(
                        {
                            "id": uid,
                            "kind": "underdetermined",
                            "format": fmt_u,
                            "pair": pair_name,
                            "template": f"under_{frame_i}",
                            "q_verb": q_verb,
                            "q_frame": q_frame,
                            "asks": "unknown",
                            "ni_is_giver": False,
                            "giver": p_a,
                            "receiver": p_b,
                            "answer_entity": "unknown",
                            "input": f"{inst_u}\n記述: {desc}\n質問: {q_text}",
                            "response": resp_u,
                        }
                    )
                    pred_rows.append({"id": uid, "predictions": cands_under})

    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    pred_rows = [pred_rows[i] for i in order]
    return rows, pred_rows


# Out-of-generator natural Japanese benchmark grounded in MIT Predicate-Argument Thesaurus (pth20210305beta).
# Distinct verb families, natural multi-clause Japanese prose, and held-out person names.
NATURAL_SCENARIOS = [
    # 能動の渡し手「に」の自然文
    {
        "suite": "N1_ni_giver_active",
        "pth_verb": "教わる",
        "pth_role_ni": "起点（人）",
        "desc": "週末の練習会で、{r}は{g}にギターの弾き方を丁寧に教わった。おかげで次の発表会では最後まで弾き切れた。",
        "q_ni": "ギターの弾き方を誰に教わりましたか。",
        "q_ga_give": "ギターの弾き方を教えたのは誰ですか。",
        "q_ga_recv": "ギターの弾き方を教わったのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N1_ni_giver_active",
        "pth_verb": "もらう",
        "pth_role_ni": "起点（人）",
        "desc": "引っ越しの片付けが終わった夕方、{r}は近所に住む{g}に古い辞書をもらった。書き込みも少なく、すぐ勉強に役立った。",
        "q_ni": "古い辞書を誰にもらいましたか。",
        "q_ga_give": "古い辞書を譲ったのは誰ですか。",
        "q_ga_recv": "古い辞書をもらったのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N1_ni_giver_active",
        "pth_verb": "いただく",
        "pth_role_ni": "起点（人）",
        "desc": "会議の合間に、{r}は先輩の{g}に地元の茶葉をいただいた。翌朝さっそく湯を沸かして味わった。",
        "q_ni": "地元の茶葉を誰にいただきましたか。",
        "q_ga_give": "地元の茶葉を差し上げたのは誰ですか。",
        "q_ga_recv": "地元の茶葉をいただいたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N1_ni_giver_active",
        "pth_verb": "借りる",
        "pth_role_ni": "起点（人）",
        "desc": "急な雨で傘を持っていなかった{r}は、玄関先で{g}に折り畳み傘を借りた。翌日の朝に乾かして返すつもりだ。",
        "q_ni": "折り畳み傘を誰に借りましたか。",
        "q_ga_give": "折り畳み傘を貸したのは誰ですか。",
        "q_ga_recv": "折り畳み傘を借りたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    # 受身の動作主「に」の自然文
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "褒める",
        "pth_role_ni": "動作主(受身)",
        "desc": "試作品の発表が終わった後、{r}は審査役だった{g}に設計の丁寧さを褒められた。次の改良への励みになった。",
        "q_ni": "設計の丁寧さを誰に褒められましたか。",
        "q_ga_give": "設計の丁寧さを褒めたのは誰ですか。",
        "q_ga_recv": "設計の丁寧さを褒められたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "叱る",
        "pth_role_ni": "動作主(受身)",
        "desc": "安全確認を省いて機械を動かしたため、{r}は現場責任者の{g}に厳しく叱られた。以後は手順書を毎回確認している。",
        "q_ni": "誰に厳しく叱られましたか。",
        "q_ga_give": "厳しく叱ったのは誰ですか。",
        "q_ga_recv": "厳しく叱られたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "助ける",
        "pth_role_ni": "動作主(受身)",
        "desc": "凍った歩道で足を滑らせた{r}は、通りかかった{g}に腕をつかまれて助けられた。大きなけがにならずに済んだ。",
        "q_ni": "足を滑らせたとき、誰に助けられましたか。",
        "q_ga_give": "足を滑らせた人物を助けたのは誰ですか。",
        "q_ga_recv": "足を滑らせて助けられたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "招待する",
        "pth_role_ni": "動作主(受身)",
        "desc": "秋の写真展の初日に、{r}は出展者である{g}に内覧会へ招待された。会場は開館前からにぎわっていた。",
        "q_ni": "内覧会へ誰に招待されましたか。",
        "q_ga_give": "内覧会へ招待したのは誰ですか。",
        "q_ga_recv": "内覧会へ招待されたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "奪う",
        "pth_role_ni": "動作主(受身)",
        "desc": "試合の終盤、ゴール前でボールを持っていた{r}は、素早く回り込んだ{g}にボールを奪われた。そのまま反撃につながった。",
        "q_ni": "ボールを誰に奪われましたか。",
        "q_ga_give": "ボールを奪ったのは誰ですか。",
        "q_ga_recv": "ボールを奪われたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N2_ni_agent_passive",
        "pth_verb": "紹介する",
        "pth_role_ni": "動作主(受身)",
        "desc": "新しい取引先との打ち合わせで、{r}は担当の{g}に専門の編集者を紹介された。翌週から原稿の相談が始まった。",
        "q_ni": "専門の編集者を誰に紹介されましたか。",
        "q_ga_give": "専門の編集者を紹介したのは誰ですか。",
        "q_ga_recv": "専門の編集者を紹介されたのは誰ですか。",
        "ans_ni": "giver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    # 語順入替と「は」「が」の対照自然文
    {
        "suite": "N3_wa_ga_scrambling",
        "pth_verb": "譲る",
        "pth_role_ni": "着点（人）",
        "desc": "長年乗っていた青い自転車は、引っ越しを機に{g}が後輩の{r}に譲った。手入れが行き届いていて今も快調に走る。",
        "q_ni": "青い自転車を誰に譲りましたか。",
        "q_ga_give": "青い自転車を譲ったのは誰ですか。",
        "q_ga_recv": "青い自転車を譲り受けたのは誰ですか。",
        "ans_ni": "receiver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N3_wa_ga_scrambling",
        "pth_verb": "売る",
        "pth_role_ni": "着点（人）",
        "desc": "古道具市の午後、{r}に手作りの木製ランプを売ったのは店主の{g}だった。包装紙に丁寧な扱い方のメモが添えられていた。",
        "q_ni": "木製ランプを誰に売りましたか。",
        "q_ga_give": "木製ランプを売ったのは誰ですか。",
        "q_ga_recv": "木製ランプを買い取ったのは誰ですか。",
        "ans_ni": "receiver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N3_wa_ga_scrambling",
        "pth_verb": "預ける",
        "pth_role_ni": "着点（人）",
        "desc": "長期の出張へ出る前日、合鍵と郵便物の管理は{g}が信頼する{r}に預けた。帰宅まで何の問題も起きなかった。",
        "q_ni": "合鍵を誰に預けましたか。",
        "q_ga_give": "合鍵を預けたのは誰ですか。",
        "q_ga_recv": "合鍵を預かったのは誰ですか。",
        "ans_ni": "receiver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    {
        "suite": "N3_wa_ga_scrambling",
        "pth_verb": "教える",
        "pth_role_ni": "着点（人）",
        "desc": "図書室の隅で、{r}に古い地図の読み方を教えたのは司書の{g}だった。地名の変遷まで詳しく解説してくれた。",
        "q_ni": "古い地図の読み方を誰に教えましたか。",
        "q_ga_give": "古い地図の読み方を教えたのは誰ですか。",
        "q_ga_recv": "古い地図の読み方を学んだのは誰ですか。",
        "ans_ni": "receiver",
        "ans_ga_give": "giver",
        "ans_ga_recv": "receiver",
    },
    # Underdetermined and unrelated scenarios (abstention expected)
    {
        "suite": "N4_abstention",
        "pth_verb": "話す",
        "pth_role_ni": "none",
        "desc": "昼休みの廊下で、{g}と{r}は来月の展示に使う古いカメラの修理費についてしばらく話し込んでいた。",
        "q_ni": "その古いカメラを誰に売りましたか。",
        "q_ga_give": "その古いカメラを修理したのは誰ですか。",
        "q_ga_recv": "その古いカメラを借りたのは誰ですか。",
        "ans_ni": "unknown",
        "ans_ga_give": "unknown",
        "ans_ga_recv": "unknown",
    },
    {
        "suite": "N4_abstention",
        "pth_verb": "見る",
        "pth_role_ni": "none",
        "desc": "駅前の書店で偶然会った{g}と{r}は、新刊の料理本を一緒に立ち読みしてから別れた。",
        "q_ni": "その料理本を誰に貸しましたか。",
        "q_ga_give": "その料理本を書いたのは誰ですか。",
        "q_ga_recv": "その料理本を買ったのは誰ですか。",
        "ans_ni": "unknown",
        "ans_ga_give": "unknown",
        "ans_ga_recv": "unknown",
    },
]

# Held-out natural Japanese personal names (zero overlap with training names).
NATURAL_NAME_PAIRS = (
    ("高橋", "佐藤"),
    ("中村", "小林"),
    ("伊藤", "渡辺"),
    ("斉藤", "木村"),
)


def build_natural_ja_benchmark() -> tuple[list[dict], list[dict]]:
    rows = []
    pred_rows = []
    for si, sc in enumerate(NATURAL_SCENARIOS):
        for pi, (na, nb) in enumerate(NATURAL_NAME_PAIRS):
            for orient, (g_name, r_name) in enumerate(((na, nb), (nb, na))):
                desc = sc["desc"].format(g=g_name, r=r_name)
                pos_g = desc.find(g_name)
                pos_r = desc.find(r_name)
                first_name = g_name if pos_g < pos_r else r_name
                last_name = r_name if first_name == g_name else g_name
                for qkey, qframe, ans_role_key in (
                    ("q_ni", "ni", "ans_ni"),
                    ("q_ga_give", "ga", "ans_ga_give"),
                    ("q_ga_recv", "ga", "ans_ga_recv"),
                ):
                    q_text = sc[qkey]
                    ans_role = sc[ans_role_key]
                    ans = g_name if ans_role == "giver" else (r_name if ans_role == "receiver" else "unknown")
                    # Both name_or_unk format AND natural sentence format (orthogonal evaluation)
                    fmt = "name_or_unk" if (pi + orient) % 2 == 0 else "sentence"
                    inst = INST_UNK if fmt == "name_or_unk" else INST_SENT
                    rid = f"nat-s{si:02d}-p{pi}-o{orient}-{qkey}-{fmt}"
                    rows.append(
                        {
                            "id": rid,
                            "suite": sc["suite"],
                            "pth_verb": sc["pth_verb"],
                            "pth_role_ni": sc["pth_role_ni"],
                            "format": fmt,
                            "q_frame": qframe,
                            "giver": g_name,
                            "receiver": r_name,
                            "answer": ans,
                            "input": f"{inst}\n記述: {desc}\n質問: {q_text}",
                        }
                    )
                    # Predictions on natural benchmark:
                    # - C_part predicts receiver for `ni` regardless of verb/voice.
                    # - C_subj predicts grammatical subject of the action clause (receiver for N1/N2, giver for N3).
                    c_part = r_name if (qframe == "ni" and sc["suite"] != "N4_abstention") else None
                    if sc["suite"] in ("N1_ni_giver_active", "N2_ni_agent_passive"):
                        c_subj = r_name
                    elif sc["suite"] == "N3_wa_ga_scrambling":
                        c_subj = g_name
                    else:
                        c_subj = None
                    pred_rows.append(
                        {
                            "id": rid,
                            "predictions": {
                                "C_sem": ans,
                                "C_part": c_part,
                                "C_subj": c_subj,
                                "C_first_mention": first_name,
                                "C_last_mention": last_name,
                            },
                        }
                    )
    return rows, pred_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def write_template_review(
    train_rows: list[dict], nat_rows: list[dict], train_pre: dict, nat_pre: dict, out_dir: Path
) -> None:
    lines = [
        "# Role Composition v2 テンプレートおよび自然文ベンチマーク確認表",
        "",
        "学習を実行する前に、代表的な学習テンプレートと外部資源 ( 述語項構造シソーラス `pth20210305beta`, MIT ) に基づく自然文ベンチマークの日本語の自然さと同定可能性検査の結果を確認するための抜粋です。",
        "",
        "## 1. 学習前同定可能性の機械検査結果",
        "",
        f"- 訓練分布 ( 決定可能 + 無関係質問、{train_pre['n_items']} 件 ): 状態 **{train_pre['status']}**、最小識別件数 `{train_pre['min_diff_observed']}` ( 基準 `{train_pre['min_diff_required']}` 以上 )",
        f"- 訓練分布における `C_sem` と各表層候補の矛盾件数: `{json.dumps(train_pre['sem_vs_competitors'], ensure_ascii=False)}`",
        f"- 訓練分布の同値類: `{json.dumps(train_pre['equivalence_classes'], ensure_ascii=False)}`",
        f"- 自然文ベンチマーク ( {nat_pre['n_items']} 件 ): 状態 **{nat_pre['status']}**、`C_sem` 対各表層候補の差 `{json.dumps(nat_pre['sem_vs_competitors'], ensure_ascii=False)}`",
        "",
        "## 2. 訓練分布の代表テンプレート ( 各型 1 件 )",
        "",
        "| 種別 | 述語組 | 形式 | 記述と質問 ( 抜粋 ) | 正解応答 |",
        "| --- | --- | --- | --- | --- |",
    ]
    seen_t = set()
    for r in train_rows:
        key = (r["kind"], r["pair"], r["template"], r["q_frame"], r["ni_is_giver"])
        if key in seen_t:
            continue
        if len(seen_t) >= 24:
            break
        seen_t.add(key)
        body = " / ".join(r["input"].splitlines()[1:])
        tag = f"{r['kind']}{'(に=渡し手)' if r['ni_is_giver'] else ''}"
        lines.append(f"| {tag} | {r['pair']} ({r['template']}) | {r['format']} | {body} | {r['response']} |")

    lines += [
        "",
        "## 3. 自然文ベンチマークの代表項目 ( 16 場面、各 1 件 )",
        "",
        "| 区分 | シソーラス見出し語と「に」の役割 | 記述と質問 | 正解 |",
        "| --- | --- | --- | --- |",
    ]
    seen_s = set()
    for r in nat_rows:
        key = (r["suite"], r["pth_verb"])
        if key in seen_s or r["q_frame"] != "ni":
            continue
        seen_s.add(key)
        body = " / ".join(r["input"].splitlines()[1:])
        lines.append(f"| {r['suite']} | {r['pth_verb']} ( {r['pth_role_ni']} ) | {body} | {r['answer']} |")

    (out_dir / "TEMPLATE-REVIEW.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--version", choices=("v2", "v2.1"), default="v2.1")
    parser.add_argument("--write-review", action="store_true")
    args = parser.parse_args()
    in_dir = args.output_dir
    in_dir.mkdir(parents=True, exist_ok=True)

    train_rows, train_preds = build_training_v2(seed=11)
    nat_rows, nat_preds = build_natural_ja_benchmark()

    train_data_path = in_dir / "role-v2-train.jsonl"
    train_preds_path = in_dir / "role-v2-train-predictions.jsonl"
    nat_data_path = in_dir / "natural-ja-benchmark.jsonl"
    nat_preds_path = in_dir / "natural-ja-benchmark-predictions.jsonl"
    train_cert_path = in_dir / "train-identifiability-certificate.json"
    eval_cert_path = in_dir / "eval-identifiability-certificate.json"

    write_jsonl(train_data_path, train_rows)
    write_jsonl(train_preds_path, train_preds)
    write_jsonl(nat_data_path, nat_rows)
    write_jsonl(nat_preds_path, nat_preds)

    train_source_id = "role-v2.1-train" if args.version == "v2.1" else "role-v2-train"
    eval_source_id = "natural-ja-benchmark"
    source_rev = args.version

    train_pre, train_cert, _ = build_precheck_certificate(
        train_preds,
        candidates=CANDIDATE_NAMES,
        semantic_candidate="C_sem",
        mode="train",
        min_diff=64,
        source_id=train_source_id,
        source_rev=source_rev,
        coordinate="train_all",
        data_sha256=sha256_file(train_data_path),
        predictions_sha256=sha256_file(train_preds_path),
        data_rows=train_rows,
        label_spec="role_train",
    )
    nat_pre, nat_cert, _ = build_precheck_certificate(
        nat_preds,
        candidates=("C_sem", "C_part", "C_subj", "C_first_mention", "C_last_mention"),
        semantic_candidate="C_sem",
        mode="eval",
        min_diff=64,
        source_id=eval_source_id,
        source_rev=source_rev,
        coordinate="eval_all",
        data_sha256=sha256_file(nat_data_path),
        predictions_sha256=sha256_file(nat_preds_path),
        data_rows=nat_rows,
        label_spec="role_eval",
    )

    if train_pre["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Train identifiability check failed: {train_pre['residuals']}")
    if nat_pre["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Natural benchmark check failed: {nat_pre['residuals']}")

    write_certificate_file(train_cert, train_cert_path)
    write_certificate_file(nat_cert, eval_cert_path)

    verify_training_certificate(
        train_cert_path,
        train_data_path,
        train_preds_path,
        candidates=CANDIDATE_NAMES,
        semantic_candidate="C_sem",
        min_diff=64,
        source_id=train_source_id,
        source_rev=source_rev,
        coordinate="train_all",
        label_spec="role_train",
    )
    eval_adm, _, eval_recomp = verify_precheck_certificate(
        eval_cert_path,
        nat_preds_path,
        data_path=nat_data_path,
        candidates=("C_sem", "C_part", "C_subj", "C_first_mention", "C_last_mention"),
        semantic_candidate="C_sem",
        mode="eval",
        min_diff=64,
        source_id=eval_source_id,
        source_rev=source_rev,
        coordinate="eval_all",
        label_spec="role_eval",
    )
    if not isinstance(eval_adm, Checked):
        raise RuntimeError(format_mismatch(eval_adm))
    if eval_recomp["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Natural benchmark verification not confirmed: {eval_recomp['residuals']}")

    if args.write_review:
        write_template_review(train_rows, nat_rows, train_pre, nat_pre, in_dir)

    print("train rows:", len(train_rows), "by kind:", dict(Counter(r["kind"] for r in train_rows)))
    print("train by format:", dict(Counter(r["format"] for r in train_rows)))
    print("train ni_is_giver count:", sum(r["ni_is_giver"] for r in train_rows))
    print("train precheck:", train_pre["status"], train_pre["sem_vs_competitors"])
    print("natural benchmark rows:", len(nat_rows), "by suite:", dict(Counter(r["suite"] for r in nat_rows)))
    print("natural precheck:", nat_pre["status"], nat_pre["sem_vs_competitors"])


if __name__ == "__main__":
    main()
