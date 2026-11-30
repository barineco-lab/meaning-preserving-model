"""段ごとの更新。更新を受ける範囲を一つに限る。"""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass

import torch

from ..model.model import Model, pad_batch
from ..world.learner_input import LearnerInput, require_learner_input
from . import losses as L

STAGE_SCOPE = {1: "字義", 2: "文法", 3: "概念"}
STAGE_SHARE = {1: 0.10, 2: 0.25, 3: 0.65}
STAGE_SHARE_REVISED = {1: 0.20, 2: 0.25, 3: 0.55}
BATCH = 16
WARMUP = 100


def scope_hash(params: list[torch.nn.Parameter]) -> str:
    h = hashlib.sha256()
    for p in params:
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def scope_hashes(model: Model) -> dict[str, str]:
    return {k: scope_hash(v) for k, v in model.scope_params().items()}


def lr_at(step: int, total: int, lr: float) -> float:
    if step < WARMUP:
        return lr * (step + 1) / WARMUP
    prog = (step - WARMUP) / max(1, total - WARMUP)
    return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, prog))))


class Batcher:
    """文書を無作為に取り、長さが近い 256 件の区画を作ってから 16 件ずつに割る。"""

    def __init__(self, n_docs: int, lengths: list[int], rng: random.Random):
        self.n, self.len, self.rng = n_docs, lengths, rng
        self.queue: list[list[int]] = []

    def _refill(self) -> None:
        idx = self.rng.sample(range(self.n), min(256, self.n))
        idx.sort(key=lambda i: self.len[i])
        bs = [idx[i: i + BATCH] for i in range(0, len(idx), BATCH)]
        self.rng.shuffle(bs)
        self.queue += bs

    def next(self) -> list[int]:
        while not self.queue:
            self._refill()
        return self.queue.pop()


class StageTrainer:
    def __init__(self, model: Model, data: LearnerInput, lr: float, total_updates: int, seed: int,
                 x3_pairs_per_batch: int = 8, solver: str = "forward", extra_scopes: tuple[str, ...] = ()):
        self.model = model
        self.data = require_learner_input(data)
        self.stage = data.stage
        self.scope = STAGE_SCOPE[self.stage]
        sp = model.scope_params()
        self.params = list(sp[self.scope]) + [p for k in extra_scopes for p in sp[k]]
        self.opt = torch.optim.Adam(self.params, lr=lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
        self.lr, self.total, self.step_i = lr, total_updates, 0
        self.rng = random.Random(seed)
        self.batcher = Batcher(len(data.docs), [len(d) for d in data.docs], self.rng)
        self.pairs_by_kind = {k: [p for p in data.pairs if p[2] == k] for k in ("X1", "X2", "X3")}
        self.x3_n = x3_pairs_per_batch
        self.solver = solver
        self.frozen = [p for k, v in sp.items() if k != self.scope and k not in extra_scopes for p in v]

    def reset_optimizer(self) -> None:
        self.opt = torch.optim.Adam(self.params, lr=self.lr, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)

    def loss(self, batch_docs: list[int] | None = None, detail: bool = False):
        ids, lens = pad_batch([list(self.data.docs[i]) for i in (batch_docs or self.batcher.next())])
        use_judge = self.stage == 3
        z, _ = self.model(ids, lens, use_judge=use_judge, solver=self.solver)
        lt = L.l_text(z, ids)
        lx = ids.new_zeros((), dtype=torch.float32)
        if self.stage in (1, 2):
            pool = self.pairs_by_kind["X1" if self.stage == 1 else "X2"]
            if pool:
                lx = L.equiv_loss(self.model, [self.rng.choice(pool) for _ in range(self.x3_n)])
        else:
            pool = self.pairs_by_kind["X3"]
            if pool:
                lx = L.exchange_loss(self.model, [(p[0], p[1]) for p in (self.rng.choice(pool) for _ in range(self.x3_n))],
                                     solver=self.solver)
        total = lt + lx
        if detail:
            return total, lt.detach(), lx.detach()
        return total

    def update(self, total: torch.Tensor) -> float:
        for g in self.opt.param_groups:
            g["lr"] = lr_at(self.step_i, self.total, self.lr)
        self.opt.zero_grad(set_to_none=True)
        total.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        self.step_i += 1
        return float(gn)

    def snapshot(self):
        import copy
        return ([p.detach().clone() for p in self.model.parameters()], copy.deepcopy(self.opt.state_dict()), self.step_i)

    def restore(self, snap) -> None:
        ps, os_, step = snap
        with torch.no_grad():
            for p, q in zip(self.model.parameters(), ps):
                p.copy_(q)
        self.opt.load_state_dict(os_)
        self.step_i = step
