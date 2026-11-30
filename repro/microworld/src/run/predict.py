"""評価用の問いの列 ( 答えの記号を除いた、問いの句点で終わる列 ) に対する答えの位置の出力。正解は読まない。"""
from __future__ import annotations

import torch

from ..model.model import Model, pad_batch
from ..world import vocab as V

ANSWER_IDS = [V.ID[s] for s in V.ANSWERS]


@torch.no_grad()
def predict_prefixes(model: Model, prefixes: list[list[int]], batch: int = 64, solver: str = "forward") -> dict:
    """各問いの句点の位置で、四つの答えの記号の logit と、語彙全体での最大の記号を返す。選択は四つの答えの記号の最大。"""
    model.eval()
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    logits4: list[list[float]] = [None] * len(prefixes)           # type: ignore
    top1: list[int] = [None] * len(prefixes)                      # type: ignore
    finite = True
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([list(prefixes[i]) for i in idx])
        z, _ = model(ids, lens, solver=solver)
        last = z[torch.arange(len(idx), device=z.device), (lens - 1).to(z.device)]
        finite = finite and bool(torch.isfinite(last).all())
        l4 = last[:, ANSWER_IDS].float().cpu()
        t1 = last.argmax(-1).cpu()
        for k, i in enumerate(idx):
            logits4[i] = [float(x) for x in l4[k]]
            top1[i] = int(t1[k])
    pred = [max(range(4), key=lambda j: l[j]) for l in logits4]
    return dict(pred=pred, logits4=logits4, top1_symbol=top1, all_finite=finite)
