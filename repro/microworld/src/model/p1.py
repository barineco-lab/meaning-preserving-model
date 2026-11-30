"""対照の学習器 P1: 概念の範囲の入力に、位置の成分を連結する。位置の成分は、列の先頭から位置 t までの記号だけで決まる ( 因果 )。
成分: 記号の同一性、記号の類、標識、文の番号、文の中の位置、直前の助詞の役割、動詞の種類。答えの記号と課題の名前は含めない。"""
from __future__ import annotations

import torch
from torch import nn

from ..world import vocab as V
from .layers import xavier_normal_
from .model import D, Model

PARTICLES = ["は", "が", "を", "と", "か", "の"]
MARKERS = ["だけ", "のみ", "その", "どちら", "どれ"]
CLASSES = ["人物", "動物", "食べ物", "性質", "軸名"]
VERB_KINDS = [["食べました", "食べた"], ["買いました", "買った"], ["来ました"]]
N_SENT, N_POS = 16, 12


def _symbol_table() -> torch.Tensor:
    n = V.N_SYM
    ident = torch.eye(n)
    cls = torch.zeros(n, len(CLASSES) + 1)
    for s, i in V.ID.items():
        c = V.symbol_class(s)
        cls[i, CLASSES.index(c) if c in CLASSES else len(CLASSES)] = 1.0
    mk = torch.zeros(n, 1)
    for m in MARKERS:
        mk[V.ID[m], 0] = 1.0
    vk = torch.zeros(n, len(VERB_KINDS))
    for j, forms in enumerate(VERB_KINDS):
        for f in forms:
            vk[V.ID[f], j] = 1.0
    return torch.cat([ident, cls, mk, vk], dim=1)


SYM = _symbol_table()
N_FEAT = SYM.shape[1] + N_SENT + N_POS + len(PARTICLES) + 1


def position_features(ids: torch.Tensor) -> torch.Tensor:
    B, T = ids.shape
    dev = ids.device
    sym = SYM.to(dev)[ids]
    period = ids == V.ID["。"]
    ar = torch.arange(T, device=dev)[None].expand(B, T)
    cum = torch.cumsum(period.long(), 1)
    sent = (cum - period.long()).clamp(max=N_SENT - 1)
    start_marker = torch.where(period, ar + 1, torch.zeros_like(ar))
    sent_start = torch.cummax(torch.cat([torch.zeros(B, 1, dtype=torch.long, device=dev), start_marker[:, :-1]], 1), 1).values
    pos = (ar - sent_start).clamp(max=N_POS - 1)
    pid = torch.tensor([V.ID[p] for p in PARTICLES], device=dev)
    is_p = (ids[:, :, None] == pid[None, None]).any(-1)
    last_idx = torch.cummax(torch.where(is_p, ar, torch.full_like(ar, -1)), 1).values
    last_tok = torch.gather(ids, 1, last_idx.clamp(min=0))
    prev = (last_tok[:, :, None] == pid[None, None]).float() * (last_idx >= 0)[:, :, None].float()
    none = (last_idx < 0).float()[:, :, None]
    return torch.cat([sym, torch.nn.functional.one_hot(sent, N_SENT).float(), torch.nn.functional.one_hot(pos, N_POS).float(), prev, none], 2)


class ModelP1(Model):
    def __init__(self, seed: int = 0):
        super().__init__("plain", seed)
        self.common.inp = nn.Linear(2 * D + N_FEAT, D)
        xavier_normal_(self.common.inp)

    def front(self, ids: torch.Tensor):
        a = self.literal(ids)
        g = self.grammar(a)
        x = self.common.inp(torch.cat([a, g, position_features(ids)], dim=-1))
        h = self.common.layer_a(x)
        return a, g, h
