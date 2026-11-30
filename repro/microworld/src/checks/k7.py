"""検査 K7 ( 互いに素の分割 ) と対の分割整合検査。"""
from __future__ import annotations

from ..world import gen as G, vocab as V


def k7_check(train_cases, acc_cases, eval_items, extra_train_strings: list[str] | None = None) -> dict:
    tr_str = {"".join(c.surface()) for c in train_cases} | set(extra_train_strings or [])
    tr_keys = {c.content_key for c in train_cases if not c.family.startswith("freq")}
    acc_str = {"".join(a.surface()) for a, _ in acc_cases} | {"".join(b.surface()) for _, b in acc_cases}
    acc_keys = {a.content_key for a, _ in acc_cases} | {b.content_key for _, b in acc_cases}
    ev = [i for i in eval_items if not i.case.labels.get("freq_set")]
    ev_str = {"".join(i.case.surface()) for i in ev}
    ev_keys = {i.case.content_key for i in ev if i.level in (1, 3)}                # 標識あり側と標識なし側の両方
    ev_keys_l1 = {i.case.content_key for i in ev if i.level == 1}
    plain_in_train = sum(1 for c in train_cases if any(t.sym in V.PLAIN_CONTENT or t.sym in V.PLAIN_AXIS for t in c.toks))
    freq_overlap = sum(1 for i in eval_items if i.case.labels.get("freq_set") and "".join(i.case.surface()) in tr_str)
    out = dict(
        string_eval_train=len(ev_str & tr_str), string_eval_acc=len(ev_str & acc_str), string_acc_train=len(acc_str & tr_str),
        content_eval_train=len(ev_keys & tr_keys), content_eval_acc=len(ev_keys & acc_keys), content_acc_train=len(acc_keys & tr_keys),
        plain_vocabulary_in_stage3_train=plain_in_train, freq_eval_exact_in_train=freq_overlap,
        level3_items_checked_both_sides=sum(1 for i in ev if i.level == 3),
        level3_items_removed=0,
        exceptions_recorded=dict(freq_context=sum(1 for i in eval_items if i.case.labels.get("freq_set")),
                                 other_kind_verb_items=sum(1 for i in ev if i.kind == "extra:otherkind")),
    )
    out["pass"] = all(out[k] == 0 for k in ("string_eval_train", "string_eval_acc", "string_acc_train", "content_eval_train",
                                           "content_eval_acc", "content_acc_train", "plain_vocabulary_in_stage3_train",
                                           "freq_eval_exact_in_train"))
    return out


def partner_split_check(cases, partners) -> int:
    bad = 0
    for c, p in zip(cases, partners):
        if p is not None and G.split_of(p.content_key) != G.split_of(c.content_key):
            bad += 1
    return bad
