from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import tempfile

import torch
import torch.nn.functional as F

from ..model.layers import PreLNLayer
from ..model.model import ABSOLUTE, NO_POSITION, Model, pad_batch
from ..run import ident as I
from ..world import vocab as V
from . import run as R
from .cond import Cond
from .sampler import StageSampler

EXPECTED_PARAMS = {"M1": 100211, "PC1": 100547, "M0": 105203, "PC0": 105539}
EXPECTED_SCOPE_PARAMS_M1 = {"字義": 4508, "文法": 38016, "概念": 57687}
TOL = 1e-4
PREFIX_LENGTHS = (0, 5, 20, 60)


def build(cond: str, seed: int = 0) -> Model:
    from .cond import parse
    c = parse(cond)
    return R.ModelFlags(seed, c.position) if c.flags else Model("plain", seed, position=c.position)


def kr1() -> dict:
    out = {}
    for name, n in EXPECTED_PARAMS.items():
        m = build(name)
        names = [k for k, _ in m.named_parameters()]
        out[name] = dict(n_params=sum(p.numel() for p in m.parameters()), expected=n, position_param_names=[k for k in names if "pos" in k.split(".")[-1]],
                         ok=bool(sum(p.numel() for p in m.parameters()) == n))
    m1 = build("M1")
    out["M1"]["scope"] = {k: sum(p.numel() for p in v) for k, v in m1.scope_params().items()}
    out["M1"]["scope_ok"] = bool(out["M1"]["scope"] == EXPECTED_SCOPE_PARAMS_M1)
    out["passed"] = bool(out["M1"]["ok"] and out["PC1"]["ok"] and not out["M1"]["position_param_names"] and not out["PC1"]["position_param_names"] and out["M1"]["scope_ok"])
    return out


@contextlib.contextmanager
def excluded_prefix_keys(m: int):
    orig = PreLNLayer.attend

    def attend(self, q, k, v, mask=None):
        t = q.shape[2]
        mask = torch.ones(t, k.shape[2], dtype=torch.bool, device=q.device).tril()
        mask[:, 1: 1 + m] = False
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return a.transpose(1, 2).reshape(q.shape[0], t, self.inner)

    PreLNLayer.attend = attend
    try:
        yield
    finally:
        PreLNLayer.attend = orig


def sample_docs(n: int, seed: int = 3, stage_step: int = 0) -> list[list[int]]:
    sm = StageSampler(seed, 1)
    docs = []
    step = 2
    while len(docs) < n:
        d, _, _ = sm.batch(step)
        docs += [x for x in d if 20 <= len(x) <= 40]
        step += 1
    return docs[:n]


def _forward(model: Model, ids: list[int]) -> torch.Tensor:
    x, lens = pad_batch([ids])
    with torch.no_grad():
        z, _ = model(x, lens, use_judge=True)
    return z[0]


def kr2(cond: str, n_docs: int = 6, seed: int = 0) -> dict:
    model = build(cond, seed)
    model.eval()
    rng = random.Random(11)
    worst = {m: 0.0 for m in PREFIX_LENGTHS}
    for d in sample_docs(n_docs):
        base = _forward(model, d)
        for m in PREFIX_LENGTHS:
            pre = [rng.randrange(2, V.N_SYM) for _ in range(m)]
            ids = [d[0]] + pre + list(d[1:])
            with excluded_prefix_keys(m):
                z = _forward(model, ids)
            diff = float((torch.cat([z[:1], z[m + 1:]]) - base).abs().max())
            worst[m] = max(worst[m], diff)
    return dict(cond=cond, max_abs_diff={str(m): v for m, v in worst.items()}, tolerance=TOL, ok=bool(all(v <= TOL for v in worst.values())))


def kr3(cond: str, seed: int = 0, n_trials: int = 20) -> dict:
    model = build(cond, seed)
    model.eval()
    layer = model.grammar.layers[0]
    rng = random.Random(5)
    worst = 0.0
    for _ in range(n_trials):
        x, y = rng.randrange(2, V.N_SYM), rng.randrange(2, V.N_SYM)
        t, s, u, T = 3, 7, rng.randrange(1, 20), 40
        ids = []
        for shift in (0, u):
            seq = [rng.randrange(2, V.N_SYM) for _ in range(T)]
            seq[s + shift], seq[t + shift] = x, y
            ids.append(seq)
        sc = []
        for seq, shift in zip(ids, (0, u)):
            with torch.no_grad():
                a = model.literal(torch.tensor([seq]))
                xin = a + model.grammar.pos[: a.shape[1]][None] if model.grammar.position == ABSOLUTE else a
                q, k, _ = layer.attn_kv(xin)
                sc.append((q[0, :, t + shift, :] * k[0, :, s + shift, :]).sum(-1) / math.sqrt(q.shape[-1]))
        worst = max(worst, float((sc[0] - sc[1]).abs().max()))
    return dict(cond=cond, max_abs_diff=worst, tolerance=TOL, ok=bool(worst <= TOL))


def kr4(cond: str, seed: int = 0, n_docs: int = 6) -> dict:
    model = build(cond, seed)
    model.eval()
    rng = random.Random(7)
    worst = 0.0
    for d in sample_docs(n_docs):
        base = _forward(model, d)
        t = rng.randrange(5, len(d) - 2)
        alt = list(d[:t]) + [rng.randrange(2, V.N_SYM) for _ in range(len(d) - t)]
        z = _forward(model, alt)
        worst = max(worst, float((z[:t] - base[:t]).abs().max()))
    return dict(cond=cond, max_abs_diff=worst, ok=bool(worst == 0.0))


FINGERPRINT = r'''
import hashlib, json, sys
import torch
sys.path.insert(0, ".")
from src.model.model import Model
from src.curriculum import run as R
from src.curriculum.sampler import StageSampler

def h(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()

def param_hashes(m):
    return {k: hashlib.sha256(p.detach().contiguous().numpy().tobytes()).hexdigest() for k, p in m.named_parameters()}

out = {}
for seed in (0, 100):
    out[f"M0_init_{seed}"] = param_hashes(Model("plain", seed))
    out[f"PC0_init_{seed}"] = param_hashes(R.ModelFlags(seed))
for mode in ("normal", "NC1", "NC2"):
    sm = StageSampler(20 * 1000 + 1, 30, mode)
    seq = []
    for step in range(90):
        docs, pairs, st = sm.batch(step)
        seq.append([docs, [(list(a), list(b)) for a, b in pairs], st])
    out[f"sampler_{mode}"] = h(seq)
sets = R.eval_sets()
for kind, d in sets.items():
    for t, es in d.items():
        out[f"evalset_{kind}_{t}"] = h([es.ids, es.y.tolist(), es.marked.tolist(), es.w.tolist(), es.gid.tolist(), es.subset.tolist()])
print(json.dumps(out))
'''


def _fingerprint(root: str) -> dict:
    r = subprocess.run([sys.executable, "-c", FINGERPRINT], cwd=root, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:])
    return json.loads(r.stdout.strip().split("\n")[-1])


def kr5() -> dict:
    run1 = _fingerprint(I.ROOT)
    run2 = _fingerprint(I.ROOT)
    same = {k: bool(run1[k] == run2[k]) for k in run1}
    m0, m1 = build("M0", 100), build("M1", 100)
    p0, p1 = dict(m0.named_parameters()), dict(m1.named_parameters())
    init_equal = {k: bool(torch.equal(p0[k], v)) for k, v in p1.items()}
    pc0, pc1 = build("PC0", 100), build("PC1", 100)
    q0, q1 = dict(pc0.named_parameters()), dict(pc1.named_parameters())
    pc_equal = {k: bool(torch.equal(q0[k], v)) for k, v in q1.items()}
    only_m0 = sorted(set(p0) - set(p1))
    return dict(deterministic=same, m1_init_equals_m0=dict(all_equal=bool(all(init_equal.values())), n=len(init_equal), only_in_m0=only_m0),
                pc1_init_equals_pc0=dict(all_equal=bool(all(pc_equal.values())), n=len(pc_equal), only_in_pc0=sorted(set(q0) - set(q1))),
                passed=bool(all(same.values()) and all(init_equal.values()) and all(pc_equal.values()) and only_m0 == ["grammar.pos"]))


def recompute_acceptance(acc: dict) -> dict:
    rl = all(v["rate63"] >= 0.90 and v["rate17"] >= 0.90 for v in acc["rule_L"]["by_seed"].values())
    gu = acc["grammar_updates_M1"]
    chosen = min(int(n) for n, v in gu["m1_grid_mean"].items() if v <= gu["m0_mean"])
    g = chosen == gu["adopted"]
    d1 = [v["delta_order"] for v in acc["order"]["M1"].values()]
    d0 = [v["delta_order"] for v in acc["order"]["M0"].values()]
    mean0 = sum(d0) / len(d0)
    sd0 = math.sqrt(sum((x - mean0) ** 2 for x in d0) / (len(d0) - 1))
    o = min(d1) >= min(d0) - 2 * sd0
    return dict(rule_L=bool(rl), grammar_updates=bool(g), chosen=chosen, order=bool(o),
                matches_stored=bool(rl == acc["rule_L"]["passed"] and g == gu["passed"] and chosen == gu["chosen"] and o == acc["order"]["passed"]),
                n_seeds=dict(L=len(acc["rule_L"]["by_seed"]), order_M1=len(d1), order_M0=len(d0)))


def kr6(path: str | None = None) -> dict:
    acc = I.j_load(path or os.path.join(R.REC, "acceptance.json"))
    return recompute_acceptance(acc)


def main() -> None:
    torch.set_num_threads(1)
    out = dict(KR1=kr1(), KR2=dict(M1=kr2("M1"), M0_control=kr2("M0")), KR3=dict(M1=kr3("M1"), M0_control=kr3("M0")), KR4=dict(M1=kr4("M1"), M0=kr4("M0")), KR5=kr5(), KR6=kr6())
    out["passed"] = dict(KR1=out["KR1"]["passed"], KR2=out["KR2"]["M1"]["ok"] and not out["KR2"]["M0_control"]["ok"], KR3=out["KR3"]["M1"]["ok"] and not out["KR3"]["M0_control"]["ok"],
                         KR4=out["KR4"]["M1"]["ok"] and out["KR4"]["M0"]["ok"], KR5=out["KR5"]["passed"], KR6=out["KR6"]["matches_stored"])
    I.j_save(os.path.join(R.REC, "kr.json"), out)
    print(out["passed"])


if __name__ == "__main__":
    main()
