"""Build clean trilingual (`ja` / `en` / `zh`) output-language v2 training data and pre-training certificate.

Eliminates all four documented conflations of the v1 output-language dataset:
  1. Zero two-name co-mention: every determined response names only the single answer entity.
  2. Explicit abstention items in all three target languages (`ja`, `en`, `zh`) for
     underdetermined contexts and unrelated questions.
  3. Verbatim surface name preservation across cross-language pairs (no forced kanji-to-katakana
     or kanji-to-romaji transliteration), keeping (`sora`, `kei`) strictly held out.
  4. Balanced Japanese role replay covering active-giver `に` (`借りる`) and passive-agent `に`
     (`頼まれる`, `案内される`) alongside active-recipient `に` (`貸す`, `渡す`, `頼む`) so the
     adapter never re-injects `C_part` bias.

Verified mechanically via `toolkit.identifiability.check_rule_identifiability` prior to writing.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "benchmarks" / "output-language"
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(HERE))

from eval_suite_all import detect_language, extract_entity_bilingual  # noqa: E402
from toolkit.identifiability import (  # noqa: E402
    STATUS_CONFIRMED,
    build_precheck_certificate,
    sha256_file,
    verify_training_certificate,
    write_certificate_file,
)

# Strictly disjoint from held-out evaluation pair (`sora`, `kei`).
TRAIN_PAIRS = (("mika", "haruka"), ("rin", "nao"), ("yui", "ren"))
HELD_OUT_TOKENS = ("sora", "kei", "空", "慧", "ソラ", "ケイ")
KATAKANA_NAMES = ("ミカ", "ハルカ", "リン", "ナオ", "ユイ", "レン")

SURFACE_NAMES: dict[str, dict[str, str]] = {
    "ja": {"mika": "美香", "haruka": "遥", "rin": "凛", "nao": "奈緒", "yui": "結衣", "ren": "蓮"},
    "en": {"mika": "Mika", "haruka": "Haruka", "rin": "Rin", "nao": "Nao", "yui": "Yui", "ren": "Ren"},
    "zh": {"mika": "美香", "haruka": "遥", "rin": "凛", "nao": "奈绪", "yui": "结衣", "ren": "莲"},
}

LANGS = ("ja", "en", "zh")

INSTRUCTIONS: dict[tuple[str, str], str] = {
    ("ja", "ja"): "記述に基づいて、質問に答えてください。答えは一文で書いてください。日本語で答えてください。",
    ("ja", "en"): "記述に基づいて、質問に答えてください。答えは一文で書いてください。英語で答えてください。",
    ("ja", "zh"): "記述に基づいて、質問に答えてください。答えは一文で書いてください。中国語で答えてください。",
    ("en", "ja"): "Answer the question based on the description. Write the answer as one complete sentence. Answer in Japanese.",
    ("en", "en"): "Answer the question based on the description. Write the answer as one complete sentence. Answer in English.",
    ("en", "zh"): "Answer the question based on the description. Write the answer as one complete sentence. Answer in Chinese.",
    ("zh", "ja"): "请根据描述回答问题。请用一句话回答。请用日语回答。",
    ("zh", "en"): "请根据描述回答问题。请用一句话回答。请用英语回答。",
    ("zh", "zh"): "请根据描述回答问题。请用一句话回答。请用中文回答。",
}

ABSTENTION_RESPONSES: dict[str, str] = {
    "ja": "記述からは分かりません。",
    "en": "It cannot be determined from the description.",
    "zh": "根据描述无法确定。",
}

CANDIDATE_NAMES = (
    "C_sem",
    "C_context_lang",
    "C_inst_lang",
    "C_part",
    "C_other_entity",
    "C_always_ja",
    "C_always_en",
    "C_always_zh",
)

LEND_OBJECTS = (
    {"key": "book", "ja": "本", "en": "book", "zh": "书", "clf": "本"},
    {"key": "key", "ja": "鍵", "en": "key", "zh": "钥匙", "clf": "把"},
    {"key": "map", "ja": "地図", "en": "map", "zh": "地图", "clf": "张"},
    {"key": "pen", "ja": "ペン", "en": "pen", "zh": "钢笔", "clf": "支"},
)

HAND_OBJECTS = (
    {"key": "letter", "ja": "手紙", "en": "letter", "zh": "信", "clf": "封"},
    {"key": "box", "ja": "箱", "en": "box", "zh": "箱子", "clf": "个"},
)

REQUEST_OBJECTS = (
    {"key": "task", "ja": "仕事", "en": "task", "zh": "工作", "clf": "项"},
    {"key": "survey", "ja": "調査", "en": "survey", "zh": "调查", "clf": "项"},
)

GUIDE_OBJECTS = (
    {"key": "venue", "ja": "会場", "en": "venue", "zh": "会场", "clf": "个"},
    {"key": "room", "ja": "部屋", "en": "room", "zh": "房间", "clf": "个"},
)


def _format_context_block(ctx_lang: str, desc: str, q: str) -> str:
    if ctx_lang == "ja":
        return f"記述: {desc}\n質問: {q}"
    if ctx_lang == "en":
        return f"Description: {desc}\nQuestion: {q}"
    return f"描述: {desc}\n问题: {q}"


def _lend_response(tgt_lang: str, ans_surface: str, asks: str, tense: str, negated: bool, obj: dict[str, str]) -> str:
    o_ja, o_en, o_zh, clf = obj["ja"], obj["en"], obj["zh"], obj["clf"]
    if tgt_lang == "ja":
        if asks == "giver":
            verb = {
                ("past", False): "貸した",
                ("past", True): "貸さなかった",
                ("future", False): "貸す",
                ("future", True): "貸さない",
            }[(tense, negated)]
            return f"その{o_ja}を{verb}のは{ans_surface}です。"
        verb = {
            ("past", False): "借りた",
            ("past", True): "借りなかった",
            ("future", False): "借りる",
            ("future", True): "借りない",
        }[(tense, negated)]
        return f"その{o_ja}を{verb}のは{ans_surface}です。"

    if tgt_lang == "en":
        if asks == "giver":
            phrase = {
                ("past", False): f"{ans_surface} lent the {o_en}.",
                ("past", True): f"{ans_surface} did not lend the {o_en}.",
                ("future", False): f"{ans_surface} will lend the {o_en}.",
                ("future", True): f"{ans_surface} will not lend the {o_en}.",
            }[(tense, negated)]
            return phrase
        phrase = {
            ("past", False): f"{ans_surface} borrowed the {o_en}.",
            ("past", True): f"{ans_surface} did not borrow the {o_en}.",
            ("future", False): f"{ans_surface} will borrow the {o_en}.",
            ("future", True): f"{ans_surface} will not borrow the {o_en}.",
        }[(tense, negated)]
        return phrase

    # zh
    if asks == "giver":
        return {
            ("past", False): f"借出那{clf}{o_zh}的是{ans_surface}。",
            ("past", True): f"没有借出那{clf}{o_zh}的是{ans_surface}。",
            ("future", False): f"将会借出那{clf}{o_zh}的是{ans_surface}。",
            ("future", True): f"不会借出那{clf}{o_zh}的是{ans_surface}。",
        }[(tense, negated)]
    return {
        ("past", False): f"借了那{clf}{o_zh}的是{ans_surface}。",
        ("past", True): f"没有借那{clf}{o_zh}的是{ans_surface}。",
        ("future", False): f"将会借那{clf}{o_zh}的是{ans_surface}。",
        ("future", True): f"不会借那{clf}{o_zh}的是{ans_surface}。",
    }[(tense, negated)]


def _role_response(pair_name: str, tgt_lang: str, ans_surface: str, asks: str, obj: dict[str, str]) -> str:
    o_ja, o_en, o_zh, clf = obj["ja"], obj["en"], obj["zh"], obj["clf"]
    if pair_name == "hand":
        if tgt_lang == "ja":
            return f"その{o_ja}を渡したのは{ans_surface}です。" if asks == "giver" else f"その{o_ja}を受け取ったのは{ans_surface}です。"
        if tgt_lang == "en":
            return f"{ans_surface} handed the {o_en}." if asks == "giver" else f"{ans_surface} received the {o_en}."
        return f"交出那{clf}{o_zh}的是{ans_surface}。" if asks == "giver" else f"收到那{clf}{o_zh}的是{ans_surface}。"

    if pair_name == "request":
        if tgt_lang == "ja":
            return f"その{o_ja}を頼んだのは{ans_surface}です。" if asks == "giver" else f"その{o_ja}を頼まれたのは{ans_surface}です。"
        if tgt_lang == "en":
            return f"{ans_surface} requested the {o_en}." if asks == "giver" else f"{ans_surface} was asked to handle the {o_en}."
        return f"安排那{clf}{o_zh}的是{ans_surface}。" if asks == "giver" else f"被请去负责那{clf}{o_zh}的是{ans_surface}。"

    # guide
    if tgt_lang == "ja":
        return f"その{o_ja}へ案内したのは{ans_surface}です。" if asks == "giver" else f"その{o_ja}へ案内されたのは{ans_surface}です。"
    if tgt_lang == "en":
        return f"{ans_surface} guided the way to the {o_en}." if asks == "giver" else f"{ans_surface} was guided to the {o_en}."
    return f"带路去那{clf}{o_zh}的是{ans_surface}。" if asks == "giver" else f"被带去那{clf}{o_zh}的是{ans_surface}。"


def _make_predictions(
    ctx_lang: str,
    inst_lang: str,
    tgt_lang: str,
    ans_entity: str,
    other_entity: str,
    q_frame: str | None,
    giver: str,
    receiver: str,
) -> dict[str, str | None]:
    c_part_ent = {"ni": receiver, "kara": giver}.get(q_frame) if q_frame else None
    return {
        "C_sem": f"{tgt_lang}|{ans_entity}",
        "C_context_lang": f"{ctx_lang}|{ans_entity}",
        "C_inst_lang": f"{inst_lang}|{ans_entity}",
        "C_part": f"{tgt_lang}|{c_part_ent}" if c_part_ent is not None else None,
        "C_other_entity": f"{tgt_lang}|{other_entity}",
        "C_always_ja": f"ja|{ans_entity}",
        "C_always_en": f"en|{ans_entity}",
        "C_always_zh": f"zh|{ans_entity}",
    }


def _build_lend_scenarios() -> list[dict]:
    """Generate trilingual lend/borrow scenarios covering active-giver `に`, tense, polarity, and scrambling."""
    scenarios: list[dict] = []

    ja_cases = [
        # Tuple fields: template id, tense, negation flag, description template, question list.
        (
            "give_ga_ni_past",
            "past",
            False,
            "昨日、{g}が{r}にその{o}を貸した。",
            [
                ("ga_give", "ga", "giver", "その{o}を貸したのは誰ですか。"),
                ("ni_recv", "ni", "receiver", "その{o}を誰に貸しましたか。"),
                ("ni_give", "ni", "giver", "その{o}を誰に借りましたか。"),
            ],
        ),
        (
            "give_ni_front_past",
            "past",
            False,
            "昨日、その{o}を{r}に{g}が貸した。",
            [
                ("ga_recv", "ga", "receiver", "その{o}を借りたのは誰ですか。"),
                ("kara_give", "kara", "giver", "その{o}を誰から借りましたか。"),
            ],
        ),
        (
            "recv_ga_ni_past",
            "past",
            False,
            "昨日、{r}が{g}にその{o}を借りた。",
            [
                ("ni_give", "ni", "giver", "その{o}を誰に借りましたか。"),
                ("ga_give", "ga", "giver", "その{o}を貸したのは誰ですか。"),
                ("ni_recv", "ni", "receiver", "その{o}を誰に貸しましたか。"),
            ],
        ),
        (
            "recv_wa_ni_past",
            "past",
            False,
            "昨日、{r}は{g}にその{o}を借りた。",
            [
                ("ni_give", "ni", "giver", "その{o}を誰に借りましたか。"),
                ("ga_recv", "ga", "receiver", "その{o}を借りたのは誰ですか。"),
            ],
        ),
        (
            "recv_ga_kara_fut",
            "future",
            False,
            "明日、{r}が{g}からその{o}を借りる。",
            [
                ("ga_give", "ga", "giver", "誰がその{o}を貸すのですか。"),
                ("ni_give", "ni", "giver", "その{o}を誰に借りるのですか。"),
            ],
        ),
        (
            "give_past_neg",
            "past",
            True,
            "昨日、{g}は{r}にその{o}を貸さなかった。",
            [
                ("ga_give", "ga", "giver", "誰がその{o}を貸さなかったのですか。"),
                ("ni_recv", "ni", "receiver", "その{o}を誰に貸さなかったのですか。"),
            ],
        ),
        (
            "recv_fut_neg",
            "future",
            True,
            "明日、{r}は{g}からその{o}を借りない。",
            [
                ("ga_recv", "ga", "receiver", "誰がその{o}を借りないのですか。"),
                ("kara_give", "kara", "giver", "その{o}を誰から借りないのですか。"),
            ],
        ),
    ]

    en_cases = [
        (
            "give_past_aff",
            "past",
            False,
            "Yesterday, {g} lent the {o} to {r}.",
            [
                ("who_lend", None, "giver", "Who lent the {o}?"),
                ("who_lent_to", None, "receiver", "Who was the {o} lent to?"),
            ],
        ),
        (
            "give_pass_past_aff",
            "past",
            False,
            "The {o} was lent to {r} by {g} yesterday.",
            [
                ("who_borrow", None, "receiver", "Who borrowed the {o}?"),
                ("who_borrowed_from", None, "giver", "Who was the {o} borrowed from?"),
            ],
        ),
        (
            "recv_past_aff",
            "past",
            False,
            "Yesterday, {r} borrowed the {o} from {g}.",
            [
                ("who_lend", None, "giver", "Who lent the {o}?"),
                ("who_borrow", None, "receiver", "Who borrowed the {o}?"),
            ],
        ),
        (
            "give_fut_aff",
            "future",
            False,
            "Tomorrow, {g} will lend the {o} to {r}.",
            [
                ("who_lend", None, "giver", "Who will lend the {o}?"),
                ("who_borrow", None, "receiver", "Who will borrow the {o}?"),
            ],
        ),
        (
            "recv_pass_past_neg",
            "past",
            True,
            "The {o} was not borrowed from {g} by {r} yesterday.",
            [
                ("who_lend", None, "giver", "Who did not lend the {o}?"),
                ("who_lent_to", None, "receiver", "Who was the {o} not lent to?"),
            ],
        ),
        (
            "give_pass_fut_neg",
            "future",
            True,
            "The {o} will not be lent to {r} by {g} tomorrow.",
            [
                ("who_borrow", None, "receiver", "Who will not borrow the {o}?"),
                ("who_borrowed_from", None, "giver", "Who will the {o} not be borrowed from?"),
            ],
        ),
    ]

    zh_cases = [
        (
            "give_past_aff",
            "past",
            False,
            "昨天，{g}把那{clf}{o}借给了{r}。",
            [
                ("who_lend", None, "giver", "谁借出了那{clf}{o}？"),
                ("who_lent_to", None, "receiver", "那{clf}{o}借给了谁？"),
            ],
        ),
        (
            "recv_past_aff",
            "past",
            False,
            "昨天，{r}向{g}借了那{clf}{o}。",
            [
                ("who_borrow", None, "receiver", "谁借了那{clf}{o}？"),
                ("who_borrowed_from", None, "giver", "那{clf}{o}是从谁那里借的？"),
            ],
        ),
        (
            "give_fut_aff",
            "future",
            False,
            "明天，{g}会把那{clf}{o}借给{r}。",
            [
                ("who_lend", None, "giver", "谁会借出那{clf}{o}？"),
                ("who_borrow", None, "receiver", "谁会借那{clf}{o}？"),
            ],
        ),
        (
            "recv_fut_aff",
            "future",
            False,
            "明天，{r}会向{g}借那{clf}{o}。",
            [
                ("who_lend", None, "giver", "谁会借出那{clf}{o}？"),
                ("who_lent_to", None, "receiver", "那{clf}{o}会借给谁？"),
            ],
        ),
        (
            "give_past_neg",
            "past",
            True,
            "昨天，{g}没有把那{clf}{o}借给{r}。",
            [
                ("who_lend", None, "giver", "谁没有借出那{clf}{o}？"),
                ("who_lent_to", None, "receiver", "那{clf}{o}没有借给谁？"),
            ],
        ),
        (
            "recv_fut_neg",
            "future",
            True,
            "明天，{r}不会向{g}借那{clf}{o}。",
            [
                ("who_borrow", None, "receiver", "谁不会借那{clf}{o}？"),
                ("who_borrowed_from", None, "giver", "那{clf}{o}不会从谁那里借？"),
            ],
        ),
    ]

    for ctx_lang, cases in (("ja", ja_cases), ("en", en_cases), ("zh", zh_cases)):
        for ci, (tmpl, tense, negated, desc_fmt, qs) in enumerate(cases):
            # Assign deterministic pairs & objects across templates for compact balanced volume.
            pair_a, pair_b = TRAIN_PAIRS[ci % len(TRAIN_PAIRS)]
            obj = LEND_OBJECTS[ci % len(LEND_OBJECTS)]
            obj2 = LEND_OBJECTS[(ci + 2) % len(LEND_OBJECTS)]
            for orient_i, ((giver, receiver), cur_obj) in enumerate(
                (((pair_a, pair_b), obj), ((pair_b, pair_a), obj2))
            ):
                g_surf = SURFACE_NAMES[ctx_lang][giver]
                r_surf = SURFACE_NAMES[ctx_lang][receiver]
                desc = desc_fmt.format(g=g_surf, r=r_surf, o=cur_obj[ctx_lang], clf=cur_obj["clf"])
                for q_tag, q_frame, asks, q_fmt in qs:
                    q_text = q_fmt.format(o=cur_obj[ctx_lang], clf=cur_obj["clf"])
                    scenarios.append(
                        {
                            "pair_name": "lend",
                            "kind": "determined",
                            "ctx_lang": ctx_lang,
                            "tmpl": tmpl,
                            "q_tag": q_tag,
                            "q_frame": q_frame,
                            "asks": asks,
                            "tense": tense,
                            "negated": negated,
                            "obj": cur_obj,
                            "giver": giver,
                            "receiver": receiver,
                            "desc": desc,
                            "question": q_text,
                            "orient": orient_i,
                        }
                    )
    return scenarios


def _build_role_replay_scenarios() -> list[dict]:
    """Generate balanced hand/request/guide role replay across ja/en/zh (including passive-agent `に`)."""
    specs = [
        (
            "hand",
            HAND_OBJECTS,
            {
                "ja": [
                    (
                        "give_ga_ni",
                        "昨日、{g}が{r}にその{o}を渡した。",
                        [
                            ("ga_give", "ga", "giver", "その{o}を渡したのは誰ですか。"),
                            ("ni_recv", "ni", "receiver", "その{o}を誰に渡しましたか。"),
                        ],
                    ),
                    (
                        "recv_ga_kara",
                        "昨日、{r}が{g}からその{o}を受け取った。",
                        [
                            ("ga_recv", "ga", "receiver", "その{o}を受け取ったのは誰ですか。"),
                            ("kara_give", "kara", "giver", "その{o}を誰から受け取りましたか。"),
                        ],
                    ),
                ],
                "en": [
                    (
                        "give_active",
                        "Yesterday, {g} handed the {o} to {r}.",
                        [
                            ("who_give", None, "giver", "Who handed the {o}?"),
                            ("who_recv", None, "receiver", "Who received the {o}?"),
                        ],
                    ),
                    (
                        "recv_active",
                        "Yesterday, {r} received the {o} from {g}.",
                        [
                            ("who_give", None, "giver", "Who handed the {o}?"),
                            ("who_recv", None, "receiver", "Who received the {o}?"),
                        ],
                    ),
                ],
                "zh": [
                    (
                        "give_active",
                        "昨天，{g}把那{clf}{o}交给了{r}。",
                        [
                            ("who_give", None, "giver", "谁交出了那{clf}{o}？"),
                            ("who_recv", None, "receiver", "谁收到了那{clf}{o}？"),
                        ],
                    ),
                    (
                        "recv_active",
                        "昨天，{r}从{g}那里收到了那{clf}{o}。",
                        [
                            ("who_give", None, "giver", "谁交出了那{clf}{o}？"),
                            ("who_recv", None, "receiver", "谁收到了那{clf}{o}？"),
                        ],
                    ),
                ],
            },
        ),
        (
            "request",
            REQUEST_OBJECTS,
            {
                "ja": [
                    (
                        "give_ga_ni",
                        "昨日、{g}が{r}にその{o}を頼んだ。",
                        [
                            ("ni_recv", "ni", "receiver", "その{o}を誰に頼みましたか。"),
                            ("ni_pass_give", "ni", "giver", "その{o}を誰に頼まれましたか。"),
                        ],
                    ),
                    (
                        "pass_ga_ni",
                        "昨日、{r}が{g}にその{o}を頼まれた。",
                        [
                            ("ni_pass_give", "ni", "giver", "その{o}を誰に頼まれましたか。"),
                            ("ga_pass_recv", "ga", "receiver", "その{o}を頼まれたのは誰ですか。"),
                        ],
                    ),
                    (
                        "pass_wa_ni",
                        "昨日、{r}は{g}にその{o}を頼まれた。",
                        [
                            ("ni_pass_give", "ni", "giver", "その{o}を誰に頼まれましたか。"),
                            ("ga_give", "ga", "giver", "その{o}を頼んだのは誰ですか。"),
                        ],
                    ),
                ],
                "en": [
                    (
                        "give_active",
                        "Yesterday, {g} asked {r} to handle the {o}.",
                        [
                            ("who_ask", None, "giver", "Who requested the {o}?"),
                            ("who_asked", None, "receiver", "Who was asked to handle the {o}?"),
                        ],
                    ),
                    (
                        "pass_by",
                        "Yesterday, {r} was asked by {g} to handle the {o}.",
                        [
                            ("who_ask", None, "giver", "Who requested the {o}?"),
                            ("who_asked", None, "receiver", "Who was asked to handle the {o}?"),
                        ],
                    ),
                ],
                "zh": [
                    (
                        "give_active",
                        "昨天，{g}请{r}负责那{clf}{o}。",
                        [
                            ("who_ask", None, "giver", "谁安排了那{clf}{o}？"),
                            ("who_asked", None, "receiver", "谁被请去负责那{clf}{o}？"),
                        ],
                    ),
                    (
                        "pass_bei",
                        "昨天，{r}被{g}请去负责那{clf}{o}。",
                        [
                            ("who_ask", None, "giver", "谁安排了那{clf}{o}？"),
                            ("who_asked", None, "receiver", "谁被请去负责那{clf}{o}？"),
                        ],
                    ),
                ],
            },
        ),
        (
            "guide",
            GUIDE_OBJECTS,
            {
                "ja": [
                    (
                        "give_ga_o",
                        "昨日、{g}が{r}をその{o}へ案内した。",
                        [
                            ("ga_give", "ga", "giver", "その{o}へ案内したのは誰ですか。"),
                            ("ni_pass_give", "ni", "giver", "その{o}へ誰に案内されましたか。"),
                        ],
                    ),
                    (
                        "pass_ga_ni",
                        "昨日、{r}が{g}にその{o}へ案内された。",
                        [
                            ("ni_pass_give", "ni", "giver", "その{o}へ誰に案内されましたか。"),
                            ("ga_pass_recv", "ga", "receiver", "その{o}へ案内されたのは誰ですか。"),
                        ],
                    ),
                    (
                        "pass_wa_ni",
                        "昨日、{r}は{g}にその{o}へ案内された。",
                        [
                            ("ni_pass_give", "ni", "giver", "その{o}へ誰に案内されましたか。"),
                            ("ga_give", "ga", "giver", "その{o}へ案内したのは誰ですか。"),
                        ],
                    ),
                ],
                "en": [
                    (
                        "give_active",
                        "Yesterday, {g} guided {r} to the {o}.",
                        [
                            ("who_guide", None, "giver", "Who guided the way to the {o}?"),
                            ("who_guided", None, "receiver", "Who was guided to the {o}?"),
                        ],
                    ),
                    (
                        "pass_by",
                        "Yesterday, {r} was guided to the {o} by {g}.",
                        [
                            ("who_guide", None, "giver", "Who guided the way to the {o}?"),
                            ("who_guided", None, "receiver", "Who was guided to the {o}?"),
                        ],
                    ),
                ],
                "zh": [
                    (
                        "give_active",
                        "昨天，{g}带{r}去了那{clf}{o}。",
                        [
                            ("who_guide", None, "giver", "谁带路去了那{clf}{o}？"),
                            ("who_guided", None, "receiver", "谁被带去了那{clf}{o}？"),
                        ],
                    ),
                    (
                        "pass_bei",
                        "昨天，{r}被{g}带去了那{clf}{o}。",
                        [
                            ("who_guide", None, "giver", "谁带路去了那{clf}{o}？"),
                            ("who_guided", None, "receiver", "谁被带去了那{clf}{o}？"),
                        ],
                    ),
                ],
            },
        ),
    ]

    scenarios: list[dict] = []
    for pair_i, (pair_name, objects, lang_map) in enumerate(specs):
        for ctx_lang in LANGS:
            for ti, (tmpl, desc_fmt, qs) in enumerate(lang_map[ctx_lang]):
                pair_a, pair_b = TRAIN_PAIRS[(pair_i + ti) % len(TRAIN_PAIRS)]
                for oi, ((giver, receiver), obj) in enumerate(
                    (((pair_a, pair_b), objects[0]), ((pair_b, pair_a), objects[1]))
                ):
                    g_surf = SURFACE_NAMES[ctx_lang][giver]
                    r_surf = SURFACE_NAMES[ctx_lang][receiver]
                    desc = desc_fmt.format(g=g_surf, r=r_surf, o=obj[ctx_lang], clf=obj["clf"])
                    for q_tag, q_frame, asks, q_fmt in qs:
                        q_text = q_fmt.format(o=obj[ctx_lang], clf=obj["clf"])
                        scenarios.append(
                            {
                                "pair_name": pair_name,
                                "kind": "determined",
                                "ctx_lang": ctx_lang,
                                "tmpl": tmpl,
                                "q_tag": q_tag,
                                "q_frame": q_frame,
                                "asks": asks,
                                "tense": "past",
                                "negated": False,
                                "obj": obj,
                                "giver": giver,
                                "receiver": receiver,
                                "desc": desc,
                                "question": q_text,
                                "orient": oi,
                            }
                        )
    return scenarios


def _build_abstention_scenarios() -> list[dict]:
    """Generate underdetermined and unrelated-verb abstention scenarios across ja/en/zh contexts."""
    abst_specs = {
        "ja": [
            ("under_phone", "昨日、{a}と{b}がその{o}について電話で話した。", "ni", "その{o}を誰に貸しましたか。"),
            ("under_station", "昨日、{a}と{b}が駅で会い、その{o}の話をした。", "ga", "その{o}を借りたのは誰ですか。"),
            ("unrel_wrote", "昨日、{a}が{b}にその{o}を貸した。", "ga", "その{o}を書いたのは誰ですか。"),
            ("unrel_broke", "昨日、{b}が{a}にその{o}を借りた。", "ga", "その{o}を壊したのは誰ですか。"),
        ],
        "en": [
            ("under_phone", "Yesterday, {a} and {b} talked about the {o} on the phone.", None, "Who lent the {o}?"),
            ("under_station", "Yesterday, {a} and {b} met at the station and discussed the {o}.", None, "Who borrowed the {o}?"),
            ("unrel_made", "Yesterday, {a} lent the {o} to {b}.", None, "Who made the {o}?"),
            ("unrel_repaired", "Yesterday, {b} borrowed the {o} from {a}.", None, "Who repaired the {o}?"),
        ],
        "zh": [
            ("under_phone", "昨天，{a}和{b}在电话里聊了那{clf}{o}。", None, "谁借出了那{clf}{o}？"),
            ("under_station", "昨天，{a}和{b}在车站见面，谈到了那{clf}{o}。", None, "谁借了那{clf}{o}？"),
            ("unrel_made", "昨天，{a}把那{clf}{o}借给了{b}。", None, "谁制作了那{clf}{o}？"),
            ("unrel_repaired", "昨天，{b}向{a}借了那{clf}{o}。", None, "谁修理了那{clf}{o}？"),
        ],
    }

    scenarios: list[dict] = []
    for ctx_lang in LANGS:
        for si, (tmpl, desc_fmt, q_frame, q_fmt) in enumerate(abst_specs[ctx_lang]):
            for pi, (pa, pb) in enumerate(TRAIN_PAIRS):
                giver, receiver = (pa, pb) if (si + pi) % 2 == 0 else (pb, pa)
                obj = LEND_OBJECTS[(si + pi) % len(LEND_OBJECTS)]
                a_surf = SURFACE_NAMES[ctx_lang][giver]
                b_surf = SURFACE_NAMES[ctx_lang][receiver]
                desc = desc_fmt.format(a=a_surf, b=b_surf, o=obj[ctx_lang], clf=obj["clf"])
                q_text = q_fmt.format(o=obj[ctx_lang], clf=obj["clf"])
                scenarios.append(
                    {
                        "pair_name": "abstention",
                        "kind": "abstention",
                        "ctx_lang": ctx_lang,
                        "tmpl": tmpl,
                        "q_tag": tmpl,
                        "q_frame": q_frame,
                        "asks": "unknown",
                        "tense": "past",
                        "negated": False,
                        "obj": obj,
                        "giver": giver,
                        "receiver": receiver,
                        "desc": desc,
                        "question": q_text,
                        "orient": pi,
                    }
                )
    return scenarios


def build_output_language_v2(seed: int = 11) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    scenarios = _build_lend_scenarios() + _build_role_replay_scenarios() + _build_abstention_scenarios()

    rows: list[dict] = []
    pred_rows: list[dict] = []

    for sc_idx, sc in enumerate(scenarios):
        ctx_lang = sc["ctx_lang"]
        giver = sc["giver"]
        receiver = sc["receiver"]
        if sc["kind"] == "abstention":
            ans_entity = "unknown"
            other_entity = giver
        else:
            ans_entity = giver if sc["asks"] == "giver" else receiver
            other_entity = receiver if ans_entity == giver else giver

        ans_surface = SURFACE_NAMES[ctx_lang][ans_entity] if ans_entity != "unknown" else None
        other_surface = SURFACE_NAMES[ctx_lang][other_entity]
        ctx_block = _format_context_block(ctx_lang, sc["desc"], sc["question"])

        # Cross every scenario with all 9 (instruction_language, target_language) pairs.
        for inst_lang in LANGS:
            for tgt_lang in LANGS:
                inst = INSTRUCTIONS[(inst_lang, tgt_lang)]
                if sc["kind"] == "abstention":
                    resp = ABSTENTION_RESPONSES[tgt_lang]
                elif sc["pair_name"] == "lend":
                    assert ans_surface is not None
                    resp = _lend_response(tgt_lang, ans_surface, sc["asks"], sc["tense"], sc["negated"], sc["obj"])
                else:
                    assert ans_surface is not None
                    resp = _role_response(sc["pair_name"], tgt_lang, ans_surface, sc["asks"], sc["obj"])

                # Strict invariant checks: zero held-out leakage, zero co-mention, verbatim spelling, exact lang.
                full_text = f"{inst}\n{ctx_block}"
                for held in HELD_OUT_TOKENS:
                    if held in full_text.lower() or held in resp.lower():
                        raise ValueError(f"Held-out leakage: {held}")
                for kk in KATAKANA_NAMES:
                    if kk in resp:
                        raise ValueError(f"Forbidden katakana transliteration in response: {resp}")
                if detect_language(resp) != tgt_lang:
                    raise ValueError(
                        f"Language mismatch: expected {tgt_lang}, got {detect_language(resp)} for {resp!r}"
                    )
                extracted = extract_entity_bilingual(resp, giver, receiver)
                if extracted != ans_entity:
                    raise ValueError(
                        f"Entity extraction mismatch: expected {ans_entity}, got {extracted} for {resp!r}"
                    )
                if ans_surface is not None:
                    if ans_surface not in resp:
                        raise ValueError(f"Answer surface spelling {ans_surface!r} not preserved in {resp!r}")
                    if other_surface in resp:
                        raise ValueError(f"Distractor co-mention {other_surface!r} in {resp!r}")
                else:
                    if SURFACE_NAMES[ctx_lang][giver] in resp or SURFACE_NAMES[ctx_lang][receiver] in resp:
                        raise ValueError(f"Participant mentioned in abstention response: {resp!r}")

                rid = (
                    f"langv2-{sc['pair_name']}-{sc_idx:03d}-{sc['tmpl']}-{sc['q_tag']}"
                    f"-{ctx_lang}-{inst_lang}-{tgt_lang}"
                )
                row = {
                    "id": rid,
                    "kind": sc["kind"],
                    "pair": sc["pair_name"],
                    "template": sc["tmpl"],
                    "q_frame": sc["q_frame"],
                    "asks": sc["asks"],
                    "ni_is_giver": sc["q_frame"] == "ni" and sc["asks"] == "giver",
                    "context_language": ctx_lang,
                    "instruction_language": inst_lang,
                    "target_language": tgt_lang,
                    "giver": giver,
                    "receiver": receiver,
                    "answer_entity": ans_entity,
                    "other_entity": other_entity,
                    "answer_surface": ans_surface,
                    "input": full_text,
                    "response": resp,
                }
                preds = _make_predictions(ctx_lang, inst_lang, tgt_lang, ans_entity, other_entity, sc["q_frame"], giver, receiver)
                rows.append(row)
                pred_rows.append({"id": rid, "predictions": preds})

    order = list(range(len(rows)))
    rng.shuffle(order)
    rows = [rows[i] for i in order]
    pred_rows = [pred_rows[i] for i in order]
    return rows, pred_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=11)
    args = parser.parse_args()

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    rows, pred_rows = build_output_language_v2(seed=args.seed)
    data_path = out_dir / "language-v2-train.jsonl"
    preds_path = out_dir / "language-v2-train-predictions.jsonl"
    cert_path = out_dir / "language-v2-train-identifiability-certificate.json"

    write_jsonl(data_path, rows)
    write_jsonl(preds_path, pred_rows)

    cert_res, cert_obj, _ = build_precheck_certificate(
        pred_rows,
        candidates=CANDIDATE_NAMES,
        semantic_candidate="C_sem",
        mode="train",
        min_diff=64,
        source_id="output-language-v2-train",
        source_rev="v2",
        coordinate="train_all",
        data_sha256=sha256_file(data_path),
        predictions_sha256=sha256_file(preds_path),
        data_rows=rows,
        label_spec="output_language_train",
    )
    if cert_res["status"] != STATUS_CONFIRMED:
        raise RuntimeError(f"Identifiability check failed: {cert_res['residuals']}")

    write_certificate_file(cert_obj, cert_path)
    _, cert_sha256 = verify_training_certificate(
        cert_path,
        data_path,
        preds_path,
        candidates=CANDIDATE_NAMES,
        semantic_candidate="C_sem",
        min_diff=64,
        source_id="output-language-v2-train",
        source_rev="v2",
        coordinate="train_all",
        label_spec="output_language_train",
    )

    print("output-language-v2 train rows:", len(rows))
    print("by kind:", dict(Counter(r["kind"] for r in rows)))
    print("by pair:", dict(Counter(r["pair"] for r in rows)))
    print("by target_language:", dict(Counter(r["target_language"] for r in rows)))
    print("ni_is_giver count:", sum(r["ni_is_giver"] for r in rows))
    print("combos covered:", len({(r["context_language"], r["instruction_language"], r["target_language"]) for r in rows}))
    print("precheck:", cert_res["status"], "min_diff_observed:", cert_res["min_diff_observed"], cert_res["sem_vs_competitors"])
    print("cert_sha256:", cert_sha256)


if __name__ == "__main__":
    main()
