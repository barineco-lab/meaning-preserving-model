"""Character-level input segmentation without word boundaries.

Removes the pre-tokenized 92-symbol vocabulary assumption by mapping raw Japanese strings
directly to individual Unicode characters (`N_CHAR = 118`: 3 specials + 115 unique characters).
Scores the 4 canonical answers (`はい`, `いいえ`, `わかりません`, `どちらとも読めます`) by exact
autoregressive character-sequence log-probability `log P(ans_chars + "。" | prefix_chars)`.
"""
from __future__ import annotations

import os
import random
import resource
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..model.layers import PreLNLayer, xavier_normal_
from ..model.model import D, NO_POSITION, Generic, Grammar, Literal, ConceptCommon, pad_batch
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..run import ident as I
from ..train import losses as LS
from ..train.concept import lr_constant
from ..world import vocab as V

CHAR_SPECIAL = [V.PAD, V.BOS, V.EOS]
CHAR_LIST = CHAR_SPECIAL + sorted({ch for sym in V.SYMBOLS[3:] for ch in sym})
N_CHAR = len(CHAR_LIST)
CHAR_ID = {ch: i for i, ch in enumerate(CHAR_LIST)}
ANS_STRINGS = ("はい", "いいえ", "わかりません", "どちらとも読めます")
ANS_CHAR_IDS = [[CHAR_ID[c] for c in (a + "。")] for a in ANS_STRINGS]
REC = os.path.join(I.ROOT, "records", "stage1c-excl-and-char")


def encode_chars(text: str, add_bos: bool = True, add_eos: bool = False) -> list[int]:
    ids = [CHAR_ID[V.BOS]] if add_bos else []
    ids.extend(CHAR_ID[ch] for ch in text)
    if add_eos:
        ids.append(CHAR_ID[V.EOS])
    return ids


def item_to_char_doc(it) -> list[int]:
    return encode_chars("".join(it.doc()), add_bos=True, add_eos=True)


def item_to_char_prefix(it) -> list[int]:
    return encode_chars("".join(it.prefix()), add_bos=True, add_eos=False)


class CharModel(nn.Module):
    """Exact same 3-scope architecture as `Model('plain')` with character vocabulary `N_CHAR`."""

    def __init__(self, seed: int = 0, max_t: int = 192, position: str = NO_POSITION):
        super().__init__()
        torch.manual_seed(seed)
        self.literal = Literal(n_sym=N_CHAR, d=D)
        self.grammar = Grammar(d=D, max_t=max_t, ln_place="final", position=position)
        self.common = ConceptCommon(d=D)
        self.W_G = nn.Linear(D, D)
        self.W_C = nn.Linear(D, D)
        xavier_normal_(self.W_G)
        xavier_normal_(self.W_C)
        torch.manual_seed(seed + 1000)
        self.judge = Generic(D)

    def forward(self, ids: torch.Tensor, lengths: torch.Tensor):
        a = self.literal(ids)
        g = self.grammar(a)
        x = self.common.inp(torch.cat([a, g], dim=-1))
        h = self.common.layer_a(x)
        j, pub = self.judge(h, lengths)
        c = h + j
        ch = self.common.ln(self.common.layer_b(c))
        z = (self.W_G(g) + self.W_C(ch)) @ self.literal.Lam.T + self.literal.b
        return z, pub


@torch.no_grad()
def score_char_answers(model: CharModel, prefixes: list[list[int]], batch: int = 128) -> np.ndarray:
    """Exact autoregressive sequence log-prob for each of the 4 canonical answers + '。'."""
    model.eval()
    n = len(prefixes)
    out = np.zeros((n, 4), dtype=np.float64)
    for ai, ans_ids in enumerate(ANS_CHAR_IDS):
        seqs = [p + ans_ids for p in prefixes]
        plen = [len(p) for p in prefixes]
        order = sorted(range(n), key=lambda i: len(seqs[i]))
        for s in range(0, n, batch):
            idx = order[s : s + batch]
            ids, lens = pad_batch([seqs[i] for i in idx])
            z, _ = model(ids, lens)
            lsm = torch.log_softmax(z[:, :-1].double(), dim=-1)
            for r, i in enumerate(idx):
                p0 = plen[i] - 1  # logit index predicting first answer char at index plen[i]
                lp = 0.0
                for k, tok_id in enumerate(ans_ids):
                    lp += float(lsm[r, p0 + k, tok_id])
                out[i, ai] = lp
    model.train()
    return out


def eval_char_adapt(model: CharModel, adapt_all: dict, stages: tuple[str, ...]) -> dict:
    res = {}
    for st in stages:
        for t in A2.TASKS:
            es = adapt_all[(st, t)]
            prefs = [item_to_char_prefix(it) for it in es.items]
            lp = score_char_answers(model, prefs)
            pred = lp.argmax(1)
            ok = pred == es.y
            mk = es.marked
            # Normalized log-prob over the 4 canonical answer strings
            lse = np.log(np.exp(lp - lp.max(1, keepdims=True)).sum(1, keepdims=True)) + lp.max(1, keepdims=True)
            norm_lp = lp - lse
            nll = -norm_lp[np.arange(len(es.y)), es.y]
            res[f"{st}|{t}"] = dict(
                n=int(len(ok)),
                acc=float(ok.mean()),
                acc_marked=float(ok[mk].mean()),
                acc_unmarked=float(ok[~mk].mean()),
                loss=float(nll.mean()),
            )
    return res


def run_char_experiment(
    steps_per_stage: int = 3000,
    seed: int = 100,
    bind_steps: int | None = None,
    tag: str | None = None,
) -> dict[str, Any]:
    """End-to-end R3 character-level segmentation test across plain -> simple -> bind (joint training)."""
    torch.set_num_threads(2)
    os.makedirs(REC, exist_ok=True)
    t0 = time.time()

    b_steps = steps_per_stage if bind_steps is None else bind_steps
    model = CharModel(seed=seed)
    opt = torch.optim.Adam(model.parameters(), lr=A2.ETA, betas=(0.9, 0.98), eps=1e-8)
    adapt_all = R1S.all_adapt_sets()
    rng = random.Random(seed * 1000 + seed)
    schedule = (("plain", steps_per_stage), ("simple", steps_per_stage), ("bind", b_steps))

    rec: dict[str, Any] = dict(
        name=tag or "R3_char_segmentation",
        n_char=N_CHAR,
        schedule=schedule,
        eta=A2.ETA,
        seed=seed,
        n_params=int(sum(p.numel() for p in model.parameters())),
        points=[],
    )

    step = 0
    for st_name, n_u in schedule:
        ev_locs = {1000, n_u} if st_name != "bind" else {2000, 4000, 7550, 10000, n_u}
        for loc in range(1, n_u + 1):
            step += 1
            docs = [item_to_char_doc(LN.sample_item(rng, LN.TASKS[i % 3], st_name)) for i in range(32)]
            ids, lens = pad_batch(docs)
            z, _ = model(ids, lens)
            loss = LS.l_text(z, ids)
            for g in opt.param_groups:
                g["lr"] = lr_constant(step - 1, A2.ETA)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            if loc in ev_locs:
                stages_ev = ("plain",) if st_name == "plain" else (("plain", "simple") if st_name == "simple" else ("simple", "bind"))
                ad = eval_char_adapt(model, adapt_all, stages_ev)
                pt = dict(total=step, stage=st_name, local=loc, train_loss=float(loss.detach()), adapt=ad, seconds=time.time() - t0)
                rec["points"].append(pt)
                print(
                    f"[{rec['name']}] step={step:5d} ({st_name}:{loc}) "
                    + " ".join(f"{k}={v['acc']:.3f}" for k, v in ad.items()),
                    flush=True,
                )

    rec["seconds"] = time.time() - t0
    rec["peak_rss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**30
    fname = f"{tag}_s{seed}.json" if tag else f"R3_char_s{seed}.json"
    out_path = os.path.join(REC, fname)
    I.j_save(out_path, rec)
    print(f"[{rec['name']}] DONE sec={rec['seconds']:.1f} -> {out_path}", flush=True)
    return rec


if __name__ == "__main__":
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
    b_steps = int(sys.argv[2]) if len(sys.argv) > 2 else None
    tag = sys.argv[3] if len(sys.argv) > 3 else None
    run_char_experiment(steps_per_stage=steps, bind_steps=b_steps, tag=tag)
