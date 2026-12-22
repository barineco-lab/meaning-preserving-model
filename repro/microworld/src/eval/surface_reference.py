"""検査 K6 の参照値: 標識の有無を含む表層の特徴が、各水準で達成する切替率。

特徴は、記号の袋 ( 各記号の出現数 )、隣り合う記号の組の袋 ( 位置に依らない )、問いの句点の直前の記号の組 ( 直近の記号の組 ) の三つ。
分類器は、四つの答えの記号への線形の分類器 ( 多項ロジスティック回帰 )。段 3 の文書の ( 問いの句点で終わる列、答えの記号 ) の組で学習する。
学習したモデル ( 概念の範囲を持つ構成 ) は使わない。評価の問いへの正解は、封印の検証の後に読む。
"""
from __future__ import annotations

import json
import os

import torch
import torch.nn as nn

from ..run import seal as S
from ..world import vocab as V
from . import metrics as M
from .states import THRESHOLDS

N = V.N_SYM
ANSWER_IDS = [V.ID[a] for a in V.ANSWERS]
ANSWER_SET = set(ANSWER_IDS)
OFF_BIGRAM = N
OFF_LAST = N + N * N
DIM = N + 2 * N * N


def feature_ids(prefix: list[int]) -> list[int]:
    ids = [t for t in prefix]
    ids += [OFF_BIGRAM + a * N + b for a, b in zip(prefix[:-1], prefix[1:])]
    if len(prefix) >= 2:
        ids.append(OFF_LAST + prefix[-2] * N + prefix[-1])
    return ids


def training_pairs(docs) -> tuple[list[list[int]], list[int]]:
    """段 3 の文書から、( 問いの句点で終わる列、答えの番号 ) を取り出す。答えの記号を持たない文書は除く。"""
    X, y = [], []
    for d in docs:
        for k, t in enumerate(d):
            if t in ANSWER_SET:
                X.append(list(d[:k])); y.append(ANSWER_IDS.index(t)); break
    return X, y


class LinearSurface(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.EmbeddingBag(DIM, 4, mode="sum")
        nn.init.zeros_(self.emb.weight)
        self.b = nn.Parameter(torch.zeros(4))

    def forward(self, feats: list[list[int]]) -> torch.Tensor:
        flat = torch.tensor([i for f in feats for i in f], dtype=torch.long)
        offs = torch.tensor([0] + [len(f) for f in feats[:-1]], dtype=torch.long).cumsum(0)
        return self.emb(flat, offs) + self.b


def train(docs, epochs: int = 4, lr: float = 0.05, batch: int = 256, seed: int = 0, l2: float = 1e-6) -> tuple[LinearSurface, dict]:
    torch.manual_seed(seed)
    X, y = training_pairs(docs)
    feats = [feature_ids(x) for x in X]
    clf = LinearSurface()
    opt = torch.optim.Adam(clf.parameters(), lr=lr, weight_decay=l2)
    yt = torch.tensor(y)
    g = torch.Generator().manual_seed(seed)
    losses = []
    for ep in range(epochs):
        perm = torch.randperm(len(feats), generator=g).tolist()
        tot = 0.0
        for s in range(0, len(perm), batch):
            idx = perm[s: s + batch]
            loss = nn.functional.cross_entropy(clf([feats[i] for i in idx]), yt[idx])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(idx)
        losses.append(tot / max(1, len(perm)))
    return clf, dict(n_train=len(feats), epochs=epochs, loss_per_epoch=losses, feature_dim=DIM)


@torch.no_grad()
def predict(clf: LinearSurface, prefixes: list[list[int]], batch: int = 512) -> list[int]:
    out = []
    for s in range(0, len(prefixes), batch):
        out += clf([feature_ids(p) for p in prefixes[s: s + batch]]).argmax(-1).tolist()
    return out


def reference_rates(items: list[dict], pred: dict[int, int]) -> dict:
    """全水準の切替率を、閾値と並べて記録する。表層の特徴が閾値に届く水準は、評価の族の採否の材料になる。"""
    out = {}
    for task in M.TASKS:
        tm = M.task_metrics(items, pred, task)
        rows = {}
        for g, s in tm["switch"].items():
            thr = THRESHOLDS["switch"][M.level_of_group(g)]
            rows[g] = dict(n_pairs=s["n_pairs"], rate=s["rate"], threshold=thr, reaches_threshold=bool(s["rate"] is not None and s["rate"] >= thr))
        out[task] = dict(switch=rows, smuggle={k: v["rate"] for k, v in tm["smuggle"].items()}, pos_acc=tm["pos"]["acc"],
                         extra_acc={k: v["acc"] for k, v in tm["extra"].items()})
    return out


def run_reference(seal_dir: str, learner_pickle: str, gen_seed: int, out_path: str | None = None, epochs: int = 4) -> dict:
    """封印を検証し、束ねた正解のファイルを読み、表層の線形分類器の切替率を記録する。"""
    token = S.verify_seal(seal_dir)
    from . import answer_key
    import pickle
    key_name = f"key_g{gen_seed}"
    prefix_name = f"prefix_g{gen_seed}"
    key = answer_key.load_key(token.bound_path(key_name), token, name=key_name)
    pre = token.bound_json(prefix_name)
    with open(learner_pickle, "rb") as f:
        data = pickle.load(f)
    clf, info = train(data["stage3"].docs, epochs=epochs)
    pred = dict(zip(pre["ids"], predict(clf, pre["prefixes"])))
    rec = dict(gen_seed=gen_seed, seal_manifest_sha256=token.manifest_sha256, classifier=dict(kind="線形 ( 多項ロジスティック回帰 )", features="記号の袋、隣り合う記号の組の袋、問いの句点の直前の記号の組"),
               training=info, rates=reference_rates(key["items"], pred))
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(rec, f, ensure_ascii=False, indent=2, default=float)
    return rec
