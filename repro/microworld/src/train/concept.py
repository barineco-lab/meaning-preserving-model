from __future__ import annotations

import torch

from ..model.model import Model, pad_batch
from ..world.sampler import UpdateSampler
from . import losses as L

WARMUP = 100


def lr_constant(step: int, eta: float, warmup: int = WARMUP) -> float:
    return eta * (step + 1) / warmup if step < warmup else eta


class ConceptTrainer:
    def __init__(self, model: Model, sampler: UpdateSampler, eta: float, warmup: int = WARMUP):
        self.model, self.sampler, self.eta, self.warmup = model, sampler, eta, warmup
        self.params = list(model.scope_params()["概念"])
        self.opt = torch.optim.Adam(self.params, lr=eta, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
        self.step_i = 0

    def update(self) -> dict:
        docs, pairs = self.sampler.batch(self.step_i)
        ids, lens = pad_batch(docs)
        z, _ = self.model(ids, lens, use_judge=True)
        lt = L.l_text(z, ids)
        lx = L.exchange_loss(self.model, [(tuple(a), tuple(b)) for a, b in pairs])
        loss = lt + lx
        for g in self.opt.param_groups:
            g["lr"] = lr_constant(self.step_i, self.eta, self.warmup)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(self.params, 1.0)
        self.opt.step()
        self.step_i += 1
        return dict(L_text=float(lt), L_X3=float(lx), grad_norm=float(gn))
