from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import torch

from ..model.model import Model, pad_batch
from ..model.p1 import ModelP1, position_features
from ..train import losses as LS
from ..world import linked as L
from ..world import sampler as SM
from ..world import vocab as V
from . import ident as I

OUT = os.path.join(I.REC, "diagnosis")


def sym(ids) -> str:
    return " ".join(V.SYMBOLS[i] for i in ids)


def d1() -> dict:
    torch.set_num_threads(1)
    s = SM.UpdateSampler(3)
    rng = random.Random(4)
    train, ev = [], []
    for i in range(20):
        task = SM.TASK_CYCLE[i % 3]
        ids, it, gk, items, m0, rm = s._task_doc(rng, task)
        ans_pos = [j for j, t in enumerate(ids) if t in I.ANS_IDS]
        ids_t, lens = pad_batch([ids])
        tgt = ids_t[:, 1:]
        mask = (tgt != LS.PAD)[0]
        train.append(dict(task=task, answer_positions=ans_pos, length=len(ids), marked_render=bool(rm), symbols=sym(ids),
                          loss_target_at_answer=[bool(mask[p - 1]) for p in ans_pos], predicted_from=[sym([ids[p - 1]]) for p in ans_pos]))
    for i in range(20):
        task = L.TASKS[i % 3]
        items = [x for x in I.eval_items(100, task) if x.marked]
        it = items[i * 7]
        pre = I.prefix_ids(it)
        full = pre + [V.ID[it.ans]]
        ev.append(dict(task=task, marked=it.marked, read_position=len(pre) - 1, read_symbol=sym([pre[-1]]), answer=it.ans, symbols=sym(pre), reads_answer_distribution_over=[V.SYMBOLS[j] for j in I.ANS_IDS],
                       answer_in_input=bool(V.ID[it.ans] in pre[-2:])))
    for r in train:
        assert r["loss_target_at_answer"] and all(r["loss_target_at_answer"])
    out = dict(train=train, eval=ev, checks=dict(
        train_answer_in_loss=all(all(r["loss_target_at_answer"]) for r in train),
        train_predicted_from_period=all(all(x == "。" for x in r["predicted_from"]) for r in train),
        eval_read_from_period=all(r["read_symbol"] == "。" for r in ev),
        eval_input_has_no_answer=all(not r["answer_in_input"] for r in ev)))
    return out


def make_model(kind: str, seed: int = 0):
    m = ModelP1(seed) if kind == "P1" else Model("plain", seed)
    st = I.ensure_stage12(100, 100, 1131)
    m.literal.load_state_dict(st["literal"])
    m.grammar.load_state_dict(st["grammar"])
    return m


def eval_questions(n: int, seed: int = 1):
    rng = random.Random(seed)
    items = []
    for task in L.TASKS:
        items += [x for x in I.eval_items(100, task) if x.marked]
    return rng.sample(items, n)


def trainable(model, scope: str) -> list:
    if scope == "concept":
        return list(model.scope_params()["概念"])
    if scope == "all":
        return [p for p in model.parameters()]
    if scope == "no_literal":
        return [p for n, p in model.named_parameters() if not n.startswith("literal.")]
    raise ValueError(scope)


def d3(kind: str, scope: str, eta: float, steps: int, n: int = 64, use_judge: bool = True) -> dict:
    torch.set_num_threads(1)
    qs = eval_questions(n)
    model = make_model(kind)
    params = trainable(model, scope)
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    ids, lens = pad_batch([I.prefix_ids(it) for it in qs])
    y = torch.tensor([I.ANS_IDS[L.ANS.index(it.ans)] for it in qs])
    curve = []
    for s in range(1, steps + 1):
        z, _ = model(ids, lens, use_judge=use_judge)
        last = z[torch.arange(n), lens - 1]
        loss = torch.nn.functional.cross_entropy(last, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 50 == 0 or s == 1:
            acc = float((last.argmax(-1) == y).float().mean())
            curve.append((s, float(loss), acc))
    return dict(kind=kind, scope=scope, eta=eta, n=n, use_judge=use_judge, n_params=sum(p.numel() for p in params), curve=curve)


def d3g(kind: str, task: str, steps: int, eta: float = 1e-3, batch: int = 64, scope: str = "concept") -> dict:
    torch.set_num_threads(1)
    rng = random.Random(7)
    tasks = L.TASKS if task == "all" else (task,)
    train = []
    for t in tasks:
        train += [it for it in L.build_sets(rng, t, "", 2500, L.SPLIT_TRAIN) if it.marked]
    ev = []
    for t in tasks:
        ev += [it for it in I.eval_items(100, t) if it.marked][:600]
    model = make_model(kind)
    params = trainable(model, scope)
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    ev_ids = [I.prefix_ids(it) for it in ev]
    ev_y = np.array([L.ANS.index(it.ans) for it in ev])
    curve = []
    for s in range(1, steps + 1):
        b = rng.sample(train, batch)
        ids, lens = pad_batch([I.prefix_ids(it) for it in b])
        z, _ = model(ids, lens)
        last = z[torch.arange(batch), lens - 1]
        y = torch.tensor([I.ANS_IDS[L.ANS.index(it.ans)] for it in b])
        loss = torch.nn.functional.cross_entropy(last, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 500 == 0:
            lp = I.answer_logprobs(model, ev_ids)
            acc = float((lp.argmax(1) == ev_y).mean())
            curve.append((s, float(loss), acc))
            print(kind, task, curve[-1], flush=True)
    return dict(kind=kind, task=task, scope=scope, eta=eta, n_train=len(train), n_eval=len(ev), curve=curve)


def d4() -> dict:
    torch.set_num_threads(1)
    m = make_model("plain")
    init = Model("plain", 100)
    scopes = {k: sum(p.numel() for p in v) for k, v in m.scope_params().items()}
    concept_ids = {id(p) for p in m.scope_params()["概念"]}
    frozen = [n for n, p in m.named_parameters() if id(p) not in concept_ids]
    lam, lam0 = m.literal.Lam.detach(), init.literal.Lam.detach()
    b, b0 = m.literal.b.detach(), init.literal.b.detach()
    rel = ((lam - lam0).norm(dim=1) / lam0.norm(dim=1)).numpy()
    ans_idx = I.ANS_IDS
    other = [i for i in range(len(rel)) if i not in ans_idx and V.SYMBOLS[i] not in V.SPECIAL]
    d1_, d2_ = G_stage_docs()
    count = {a: sum(d.count(a) for d in d1_) + sum(d.count(a) for d in d2_) for a in V.ANSWERS}
    z = torch.zeros(1)
    return dict(scope_param_counts=scopes, frozen_in_concept_stage=frozen,
                Lam_relative_change_answers={V.SYMBOLS[i]: float(rel[i]) for i in ans_idx}, Lam_relative_change_others_mean=float(rel[other].mean()),
                bias_change_answers={V.SYMBOLS[i]: float(b[i] - b0[i]) for i in ans_idx}, answer_token_counts_in_stage12_docs=count,
                answer_logit_path="z = (W_G g + W_C ln(layer_b(c))) Lam^T + b。Lam と b は字義の範囲で、概念の段では固定")


def G_stage_docs():
    from ..world import gen as G
    d1, _ = G.gen_stage1(100, 3000)
    d2, _ = G.gen_stage2(100, 12000)
    return d1, d2


def feature_matrix(items, mode: str) -> np.ndarray:
    rows = []
    for it in items:
        ids = torch.tensor([I.prefix_ids(it)])
        f = position_features(ids)[0].numpy()
        if mode == "pool":
            rows.append(np.concatenate([f.mean(0), f[-1]]))
        else:
            pad = np.zeros((104, f.shape[1]), dtype=np.float32)
            pad[: len(f)] = f
            rows.append(pad.reshape(-1))
    return np.array(rows, dtype=np.float32)


def d2() -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    rng = random.Random(11)
    out = {}
    for task in L.TASKS:
        tr = [it for it in L.build_sets(rng, task, "", 2500, L.SPLIT_TRAIN) if it.marked][:3000]
        ev = [it for it in I.eval_items(100, task) if it.marked]
        ytr = np.array([L.ANS.index(it.ans) for it in tr])
        yev = np.array([L.ANS.index(it.ans) for it in ev])
        r = dict(n_train=len(tr), n_eval=len(ev), majority=float(np.bincount(yev).max() / len(yev)))
        for mode in ("pool", "flat"):
            xtr, xev = feature_matrix(tr, mode), feature_matrix(ev, mode)
            lr = LogisticRegression(max_iter=300, C=1.0).fit(xtr, ytr)
            r[f"logreg_{mode}"] = dict(train=float(lr.score(xtr, ytr)), eval=float(lr.score(xev, yev)))
            mlp = MLPClassifier((128,), max_iter=200, random_state=0).fit(xtr, ytr)
            r[f"mlp_{mode}"] = dict(train=float(mlp.score(xtr, ytr)), eval=float(mlp.score(xev, yev)))
        out[task] = r
        print(task, r, flush=True)
    return out


class ModelHint(ModelP1):

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        from torch import nn
        from ..model.layers import xavier_normal_
        from ..model.model import D
        from ..model.p1 import N_FEAT
        self.common.inp = nn.Linear(2 * D + N_FEAT + 1, D)
        xavier_normal_(self.common.inp)
        self.flags = None

    def front(self, ids):
        a = self.literal(ids)
        g = self.grammar(a)
        feats = torch.cat([position_features(ids), self.flags[:, : ids.shape[1], None]], dim=-1)
        x = self.common.inp(torch.cat([a, g, feats], dim=-1))
        h = self.common.layer_a(x)
        return a, g, h


def match_flags(ids_list: list[list[int]]) -> torch.Tensor:
    period = V.ID["。"]
    T = max(len(x) for x in ids_list)
    out = torch.zeros(len(ids_list), T)
    for b, ids in enumerate(ids_list):
        ends = [i for i, t in enumerate(ids) if t == period]
        starts = [1] + [e + 1 for e in ends[:-1]]
        sents = list(zip(starts, ends))
        qs, qe = sents[-1]
        q = ids[qs:qe]
        person = q[0]
        food = q[q.index(V.ID["を"]) - 1]
        for st, en in sents[:-1]:
            seg = ids[st:en]
            if person in seg and food in seg:
                out[b, st: en + 1] = 1.0
    return out


def d5(steps: int = 3000, batch: int = 64, eta: float = 1e-3) -> dict:
    torch.set_num_threads(1)
    rng = random.Random(7)
    train = [it for it in L.build_sets(rng, "zen", "", 2500, L.SPLIT_TRAIN) if it.marked]
    ev = [it for it in I.eval_items(100, "zen") if it.marked][:600]
    model = ModelHint(0)
    st = I.ensure_stage12(100, 100, 1131)
    model.literal.load_state_dict(st["literal"])
    model.grammar.load_state_dict(st["grammar"])
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98))
    ev_ids = [I.prefix_ids(it) for it in ev]
    ev_y = np.array([L.ANS.index(it.ans) for it in ev])
    curve = []
    for s in range(1, steps + 1):
        b = rng.sample(train, batch)
        pre = [I.prefix_ids(it) for it in b]
        ids, lens = pad_batch(pre)
        model.flags = match_flags(pre)
        z, _ = model(ids, lens)
        last = z[torch.arange(batch), lens - 1]
        y = torch.tensor([I.ANS_IDS[L.ANS.index(it.ans)] for it in b])
        loss = torch.nn.functional.cross_entropy(last, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        if s % 250 == 0:
            accs = []
            for k in range(0, len(ev_ids), 200):
                chunk = ev_ids[k: k + 200]
                ids_e, lens_e = pad_batch(chunk)
                model.flags = match_flags(chunk)
                with torch.no_grad():
                    ze, _ = model(ids_e, lens_e)
                lp = ze[torch.arange(len(chunk)), lens_e - 1][:, I.ANS_IDS]
                accs += (lp.argmax(1).numpy() == ev_y[k: k + 200]).tolist()
            curve.append((s, float(loss), float(np.mean(accs))))
            print("hint zen", curve[-1], flush=True)
    return dict(task="zen", steps=steps, curve=curve)


def save(name: str, obj) -> None:
    I.j_save(os.path.join(OUT, name), obj)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "d3":
        r = d3(sys.argv[2], sys.argv[3], float(sys.argv[4]), int(sys.argv[5]))
        save(f"d3_{r['kind']}_{r['scope']}_{r['eta']:g}.json", r)
        print(r["kind"], r["scope"], r["eta"], r["curve"][-3:], flush=True)
    if cmd == "d5":
        save("d5_hint_zen.json", d5())
    if cmd == "d2":
        save("d2.json", d2())
    if cmd == "d4":
        r = d4()
        save("d4.json", r)
        print(json.dumps(r, ensure_ascii=False)[:1500])
    if cmd == "d3g":
        scope = sys.argv[5] if len(sys.argv) > 5 else "concept"
        r = d3g(sys.argv[2], sys.argv[3], int(sys.argv[4]), scope=scope)
        save(f"d3g_{r['kind']}_{r['task']}_{scope}.json", r)
    if cmd == "d1":
        r = d1()
        save("d1.json", r)
        print(json.dumps(r["checks"]))
