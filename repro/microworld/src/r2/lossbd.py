"""損失の内訳 ( 仕様 第 6.2 節 ): 文をまたぐ依存を持つ記号の損失、それ以外の記号の損失、交換の損失。

文をまたぐ依存を持つ記号は、述定の外の文で決まる記号で、「その」の次の食べ物、問いの食べ物、問いの性質である。
内訳は、適合の標本の順方向と同じ通過から得る。
"""
from __future__ import annotations

import random

import numpy as np
import torch

from ..curriculum import learn as LN
from ..model.model import Model, pad_batch
from ..run import ident as I
from ..train import losses as LS
from ..world import gen as G

DEP_SLOTS = {("REFS", "noun"), ("QREL", "qnoun"), ("QREL", "qprop"), ("QEV", "qobj"), ("QBEL", "qnoun"), ("QBEL", "qprop")}
_DEP: dict = {}


def dep_targets(es) -> list[np.ndarray]:
    """適合の標本の文書ごとの、文をまたぐ依存を持つ記号の位置 ( 接頭辞の記号列での位置。BOS は位置 0 )。"""
    key = id(es)
    if key not in _DEP:
        out = []
        for it in es.items:
            toks = it.case.toks[: it.case.q_end + 1]
            out.append(np.array([j + 1 for j, t in enumerate(toks) if (t.stype, t.slot) in DEP_SLOTS], dtype=np.int64))
        _DEP[key] = out
    return _DEP[key]


@torch.no_grad()
def adapt_pass(model: Model, es, batch: int = 256) -> tuple[np.ndarray, dict]:
    """答えの対数確率 ( R1 の logprobs と同じ値 ) と、記号ごとの損失の内訳を一回の通過で返す。"""
    deps = dep_targets(es)
    ids_all = es.ids
    model.eval()
    order = sorted(range(len(ids_all)), key=lambda i: len(ids_all[i]))
    lp_out = np.zeros((len(ids_all), 4))
    dep_sum = oth_sum = 0.0
    dep_n = oth_n = 0
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([ids_all[i] for i in idx])
        z, _ = model(ids, lens)
        ar = torch.arange(len(idx))
        last = z[ar, lens - 1]
        lp_out[idx] = torch.log_softmax(last.double(), -1)[:, I.ANS_IDS].cpu().numpy()
        lsm = torch.log_softmax(z[:, :-1].double(), -1)
        nll = -lsm.gather(-1, ids[:, 1:, None]).squeeze(-1)
        valid = torch.arange(ids.shape[1] - 1)[None, :] < (lens - 1)[:, None]
        dmask = torch.zeros_like(valid)
        for r, i in enumerate(idx):
            if len(deps[i]):
                dmask[r, torch.as_tensor(deps[i] - 1)] = True
        dmask &= valid
        omask = valid & ~dmask
        dep_sum += float((nll * dmask).sum())
        oth_sum += float((nll * omask).sum())
        dep_n += int(dmask.sum())
        oth_n += int(omask.sum())
    model.train()
    return lp_out, dict(loss_dep=(dep_sum / dep_n if dep_n else None), n_dep=dep_n, loss_other=oth_sum / oth_n, n_other=oth_n)


_XP: dict = {}


def exchange_pairs(stage: str, n: int = 24) -> list:
    if stage not in _XP:
        rng = random.Random(9300 + ("plain", "simple", "mid", "complex").index(stage))
        pairs = []
        for k in range(n):
            p = LN.sample_pair(rng, LN.TASKS[k % 3], stage)
            pairs.append((tuple(G.to_ids(p[0])), tuple(G.to_ids(p[1]))))
        _XP[stage] = pairs
    return _XP[stage]


@torch.no_grad()
def exchange_value(model: Model, stage: str) -> float | None:
    if stage == "plain":
        return None
    model.eval()
    v = float(LS.exchange_loss(model, exchange_pairs(stage)))
    model.train()
    return v
