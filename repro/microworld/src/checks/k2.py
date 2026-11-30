import random
from collections import defaultdict

import torch

from ..model.model import Model, pad_batch
from ..train.losses import diff_masks


def _tv(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return 0.5 * (p - q).abs().sum(-1)


@torch.no_grad()
def k2_measure(model: Model, pairs: list[tuple[list[int], list[int]]], changes: list[bool], seed: int = 0, batch: int = 32) -> dict:
    rng = random.Random(seed)
    model.eval()
    by_len = defaultdict(list)
    for i, (a, b) in enumerate(pairs):
        by_len[len(a)].append(i)
    rows: dict[int, dict] = {}
    for n, idx in sorted(by_len.items()):
        order = idx[:]
        rng.shuffle(order)
        partner = {order[k]: order[(k + 1) % len(order)] for k in range(len(order))}
        for s in range(0, len(idx), batch):
            chunk = idx[s: s + batch]
            A = [pairs[i][0] for i in chunk]
            As = [pairs[i][1] for i in chunk]
            ids_a, len_a = pad_batch(A)
            ids_s, len_s = pad_batch(As)
            dm, qm, last = diff_masks(A, As, ids_a.shape[1])
            z_a, _ = model(ids_a, len_a)
            z_s, pub = model(ids_s, len_s)
            z_sw, _ = model(ids_a, len_a, override=(pub, dm))
            cm = torch.zeros_like(dm)
            for r in range(len(chunk)):
                suffix = [t for t in range(ids_a.shape[1]) if bool(qm[r, t])]
                k = int(dm[r].sum())
                for t in rng.sample(suffix, min(k, len(suffix))):
                    cm[r, t] = True
            z_c, _ = model(ids_a, len_a, override=(pub, cm))
            others = [pairs[partner[i]][1] for i in chunk]
            ids_o, len_o = pad_batch(others)
            _, pub_other = model(ids_o, len_o)
            z_o, _ = model(ids_a, len_a, override=(pub_other, dm))
            ar = torch.arange(len(chunk))
            p = {k: torch.softmax(z[ar, last], -1) for k, z in (("a", z_a), ("s", z_s), ("sw", z_sw), ("c", z_c), ("o", z_o))}
            for r, i in enumerate(chunk):
                rows[i] = dict(swap_tv=float(_tv(p["sw"][r], p["a"][r])), suffix_control_tv=float(_tv(p["c"][r], p["a"][r])),
                               swap_agree=float(1 - _tv(p["s"][r], p["sw"][r])), other_pair_agree=float(1 - _tv(p["s"][r], p["o"][r])),
                               distinct=float(_tv(p["a"][r], p["s"][r])), answer_changes=bool(changes[i]))
    model.train()

    def agg(rs: list[dict]) -> dict:
        if not rs:
            return dict(n=0)
        m = lambda k: sum(r[k] for r in rs) / len(rs)
        return dict(n=len(rs), swap_tv=m("swap_tv"), suffix_control_tv=m("suffix_control_tv"), swap_agree=m("swap_agree"),
                    other_pair_agree=m("other_pair_agree"), distinct=m("distinct"))
    allr = [rows[i] for i in sorted(rows)]
    return dict(all=agg(allr), answer_changing=agg([r for r in allr if r["answer_changes"]]), answer_keeping=agg([r for r in allr if not r["answer_changes"]]))
