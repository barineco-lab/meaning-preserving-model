from __future__ import annotations

import json
import math
import os
import random
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from ..model.layers import xavier_normal_
from ..model.model import ABSOLUTE, D, NO_POSITION, Model, pad_batch
from ..reader import flags as FL
from ..reader.tables import get_tables
from ..run import ident as I
from ..train import losses as LS
from ..train.concept import lr_constant
from ..train.stages import scope_hash
from ..world import vocab as V
from . import evalsets as EV
from . import learn as LN
from .cond import Cond, parse
from .sampler import StageSampler

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "cur")
REC = os.path.join(ROOT, "records", "s1-position-removal")
E_REC = os.path.join(ROOT, "records", "curriculum")
TASKS = LN.TASKS
ANS_IDS = I.ANS_IDS
GRAMMAR_UPDATES = {ABSOLUTE: 1131, NO_POSITION: 1600}
TOP_TIME = 1800.0
FLAG_NAMES = ("mem", "sub", "has", "neg", "food_a", "food_b", "ref")
_FC: dict = {}


def j_save(path: str, obj) -> None:
    I.j_save(path, obj)


def flags_tensor(ids: torch.Tensor) -> torch.Tensor:
    T = get_tables()
    B, L = ids.shape
    out = np.zeros((B, L, len(FLAG_NAMES)), dtype=np.float32)
    for b in range(B):
        row = ids[b].tolist()
        n = L
        while n > 0 and row[n - 1] == 0:
            n -= 1
        syms = [V.SYMBOLS[i] for i in row[:n]]
        if syms and syms[0] == V.BOS:
            syms = syms[1:]
        end = None
        for i in range(len(syms) - 1):
            if syms[i] == "か" and syms[i + 1] == "。":
                end = i + 2
                break
        if end is None:
            continue
        key = tuple(syms[:end])
        F = _FC.get(key)
        if F is None:
            F = FL.select(FL.flag_matrix(T, list(key)), FLAG_NAMES)
            if len(_FC) < 200000:
                _FC[key] = F
        m = min(len(F), L)
        out[b, :m] = F[:m]
    return torch.from_numpy(out)


class ModelFlags(Model):
    def __init__(self, seed: int = 0, position: str = ABSOLUTE):
        super().__init__("plain", seed, position=position)
        self.common.inp = nn.Linear(2 * D + len(FLAG_NAMES), D)
        xavier_normal_(self.common.inp)

    def front(self, ids: torch.Tensor):
        a = self.literal(ids)
        g = self.grammar(a)
        x = self.common.inp(torch.cat([a, g, flags_tensor(ids)], dim=-1))
        h = self.common.layer_a(x)
        return a, g, h


def build_model(cond: Cond, gen: int, train: int) -> Model:
    m = ModelFlags(train, cond.position) if cond.flags else Model("plain", train, position=cond.position, unit=cond.unit)
    st = I.ensure_stage12(gen, train, GRAMMAR_UPDATES[cond.position], cond.position)
    m.literal.load_state_dict(st["literal"])
    m.grammar.load_state_dict(st["grammar"])
    return m


def fixed_hash(m: Model) -> str:
    return scope_hash(list(m.literal.parameters()) + list(m.grammar.parameters()))


_E: dict = {}
TIME_STAGES = ("plain", "simple", "mid", "complex")


def eval_sets() -> dict:
    if "e" in _E:
        return _E["e"]
    pid = EV.prefix_ids_item
    out = dict(S={}, C={}, P={}, accS={}, accC={}, M={})
    for t in TASKS:
        mid = EV.build_mid(t)
        if mid:
            out["M"][t] = EV.make_evalset("M", t, mid, pid)
        out["S"][t] = EV.make_evalset("S", t, EV.build_simple(t), pid)
        out["P"][t] = EV.make_evalset("P", t, EV.build_plain_validation(t), pid)
        out["accS"][t] = EV.make_evalset("accS", t, EV.build_simple_acceptance(t), pid)
        out["C"][t] = EV.make_evalset("C", t, EV.complex_eval(t), pid)
        out["accC"][t] = EV.make_evalset("accC", t, EV.complex_acceptance(t), pid)
    _E["e"] = out
    return out


_PROBE: dict = {}


def probe_sets() -> dict:
    if "p" in _PROBE:
        return _PROBE["p"]
    out = {}
    for si, stage in enumerate(LN.STAGES):
        for ti, t in enumerate(TASKS):
            rng = random.Random(9000 + 10 * si + ti)
            items = [LN.sample_item(rng, t, stage, marked=True) for _ in range(1000)]
            out[(stage, t)] = EV.make_evalset(f"probe_{stage}", t, items, EV.prefix_ids_item)
    _PROBE["p"] = out
    return out


_ADAPT: dict = {}
ADAPT_STAGES = ("plain", "simple", "mid", "complex")


def adapt_sets() -> dict:
    """適合の観測に使う、各段の学習の分布から取った標本 ( 1 段 1 判断 1,000 文書。標識を文書ごとに 1/2 で選ぶ )。"""
    if "a" in _ADAPT:
        return _ADAPT["a"]
    out = {}
    for si, stage in enumerate(ADAPT_STAGES):
        for ti, t in enumerate(TASKS):
            rng = random.Random(9100 + 10 * si + ti)
            items = [LN.sample_item(rng, t, stage) for _ in range(1000)]
            out[(stage, t)] = EV.make_evalset(f"adapt_{stage}", t, items, EV.prefix_ids_item)
    _ADAPT["a"] = out
    return out


def eval_adapt(model: Model, stages: tuple[str, ...]) -> dict:
    out = {}
    sets = adapt_sets()
    for stage in stages:
        for t in TASKS:
            es = sets[(stage, t)]
            lp = logprobs(model, es)
            ok = lp.argmax(1) == es.y
            nll = -lp[np.arange(len(es.y)), es.y]
            mk = es.marked
            out[f"{stage}|{t}"] = dict(n=int(len(ok)), acc=float(ok.mean()), acc_marked=float(ok[mk].mean()), acc_unmarked=float(ok[~mk].mean()), loss=float(nll.mean()), n_marked=int(mk.sum()))
    return out


def _lp(model: Model, es: EV.EvalSet, lps: dict | None, key: tuple) -> np.ndarray:
    if lps is not None and key in lps:
        return lps[key]
    lp = logprobs(model, es)
    if lps is not None:
        lps[key] = lp
    return lp


def logprobs(model: Model, es: EV.EvalSet, batch: int = 256) -> np.ndarray:
    return logprobs_ids(model, es.ids, batch)


@torch.no_grad()
def logprobs_ids(model: Model, ids_all: list[list[int]], batch: int = 256) -> np.ndarray:
    model.eval()
    order = sorted(range(len(ids_all)), key=lambda i: len(ids_all[i]))
    out = np.zeros((len(ids_all), 4))
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([ids_all[i] for i in idx])
        z, _ = model(ids, lens)
        last = z[torch.arange(len(idx)), lens - 1]
        out[idx] = torch.log_softmax(last.double(), -1)[:, ANS_IDS].cpu().numpy()
    model.train()
    return out


def metrics(lp: np.ndarray, es: EV.EvalSet, mask: np.ndarray, balance: bool = False) -> dict:
    ok = lp.argmax(1) == es.y
    mm = mask & es.marked
    if mm.sum() == 0:
        return dict(n=0)
    w = es.w[mm].astype(float).copy()
    if balance:
        cnt = np.bincount(es.y[mm], minlength=4).astype(float)
        w = 1.0 / cnt[es.y[mm]]
    nll = -lp[np.arange(len(es.y)), es.y][mm]
    o1 = float((w * nll).sum() / w.sum())
    var1 = float((w * (nll - o1) ** 2).sum() / w.sum())
    o3 = float((w * ok[mm]).sum() / w.sum())
    gid = es.gid[mask]
    ug = np.unique(gid)
    wrong = np.bincount(gid, weights=(~ok[mask]).astype(float), minlength=es.n_groups)
    o2 = float((wrong[ug] == 0).mean())
    return dict(O1=o1, var1=var1, O2=o2, O3=o3, n=int(mm.sum()), n_eff=float(w.sum() ** 2 / (w ** 2).sum()), n_groups=int(len(ug)))


def eval_S(model: Model, sets: dict, lps: dict | None = None) -> dict:
    out = {}
    for t in TASKS:
        es = sets["S"][t]
        lp = _lp(model, es, lps, ("S", t))
        bal = t == "excl"
        out[t] = {sub: metrics(lp, es, (es.subset == sub) if sub != "all" else np.ones(len(es.y), bool), bal) for sub in ("a", "b", "all")}
    return out


def eval_M(model: Model, sets: dict, lps: dict | None = None) -> dict:
    out = {}
    for t, es in sets["M"].items():
        lp = _lp(model, es, lps, ("M", t))
        out[t] = metrics(lp, es, np.ones(len(es.y), bool))
    return out


def eval_C(model: Model, sets: dict, lps: dict | None = None) -> dict:
    out = {}
    for t in TASKS:
        es = sets["C"][t]
        lp = _lp(model, es, lps, ("C", t))
        r = metrics(lp, es, np.ones(len(es.y), bool))
        ok = lp.argmax(1) == es.y
        o7 = I.o7_cells(t, es.items, ok)
        r["O7"] = dict(delta=o7["delta"], w=o7["w"], strata=o7["strata"], flat=bool(o7["delta"] <= o7["w"]))
        if t == "ref":
            r["key"] = metrics(lp, es, EV.c_key_mask(es.items))
        out[t] = r
    return out


def eval_P(model: Model, sets: dict, lps: dict | None = None) -> dict:
    out = {}
    for t in TASKS:
        es = sets["P"][t]
        lp = _lp(model, es, lps, ("P", t))
        out[t] = dict(O0=float((lp.argmax(1) == es.y).mean()), n=int(len(es.y)))
    return out


def eval_acc(model: Model, sets: dict, kind: str) -> dict:
    out = {}
    for t in TASKS:
        es = sets[kind][t]
        out[t] = metrics(logprobs(model, es), es, np.ones(len(es.y), bool), balance=(t == "excl" and kind == "accS"))
    return out


def eval_train(model: Model) -> dict:
    out = {}
    for (stage, t), es in probe_sets().items():
        lp = logprobs(model, es)
        out[f"{stage}|{t}"] = float((lp.argmax(1) == es.y).mean())
    return out


def acc_index(accS: dict, accC: dict) -> float:
    num = den = 0.0
    for d in (accS, accC):
        for t in TASKS:
            r = d[t]
            if r.get("n", 0):
                num += r["n"] * r["O1"]
                den += r["n"]
    return num / den


def positions(schedule: tuple[tuple[str, int], ...]) -> list[tuple[int, int, int]]:
    out, offset = [], 0
    for s, (_, u) in enumerate(schedule):
        g = 100
        pts = []
        while g < u:
            pts.append(g)
            g *= 2
        pts.append(u)
        out += [(offset + p, s, p) for p in pts]
        offset += u
    return out


def default_schedule(U: int, stages: int = 3) -> tuple[tuple[str, int], ...]:
    return tuple((name, U) for name in LN.STAGES[:stages])


def run_name(cond: Cond, gen: int, train: int, eta: float, U: int, stages: int, tag: str = "") -> str:
    return f"{cond.name}{tag}_g{gen}_t{train}_e{eta:g}_U{U}s{stages}"


def train_loop(cond: Cond, gen: int, train: int, eta: float, schedule: tuple[tuple[str, int], ...], on_point, time_limit: float, max_steps: int | None = None, points: list[tuple[int, int, int]] | None = None) -> dict:
    """段の列に従って概念の範囲を学習し、格子の点ごとに on_point を呼ぶ。評価は学習の乱数に触れない。"""
    torch.set_num_threads(1)
    t0 = time.time()
    model = build_model(cond, gen, train)
    h0 = fixed_hash(model)
    sampler = StageSampler(gen * 1000 + train, schedule[0][1], cond.mode, schedule)
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98), eps=1e-8, weight_decay=0.0)
    pos = {p[0]: p for p in (positions(schedule) if points is None else points)}
    total = sum(u for _, u in schedule) if max_steps is None else max_steps
    t_eval = 0.0
    t_setup = time.time() - t0
    status = "complete"
    for step in range(total):
        docs, pairs, stage = sampler.batch(step)
        ids, lens = pad_batch(docs)
        z, _ = model(ids, lens, use_judge=True)
        loss = LS.l_text(z, ids)
        lx = LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs]) if pairs else None
        if lx is not None:
            loss = loss + lx
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, eta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        done = step + 1
        if done in pos:
            te = time.time()
            _, s, p = pos[done]
            stop = on_point(model, done, s, p, float(loss), t0)
            t_eval += time.time() - te
            if stop is True:
                status = "stopped"
                break
        if time.time() - t0 > time_limit:
            status = "incomplete"
            break
    return dict(status=status, seconds=time.time() - t0, t_setup=t_setup, t_eval_total=t_eval, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30,
                fixed_hash_equal=bool(fixed_hash(model) == h0), stage_log_monotone=bool(all(a <= b for a, b in zip(sampler.stage_log, sampler.stage_log[1:]))),
                stage_counts=dict(sampler.stage_counts), plain_content_counts={t: dict(n_contents=len(c), min=min(c.values()) if c else 0, max=max(c.values()) if c else 0, total=sum(c.values())) for t, c in sampler.plain_counts.items()},
                n_params=int(sum(p.numel() for p in model.parameters())), model=model, sampler=sampler)


def run(cond: Cond, gen: int, train: int, eta: float, U: int, stages: int = 3, tag: str = "", time_limit: float = TOP_TIME + 60) -> dict:
    sets = eval_sets()
    probe_sets()
    schedule = default_schedule(U, stages)
    total = stages * U
    rec = dict(cond=cond.name, gen=gen, train=train, eta=eta, U=U, stages=stages, status="running", points=[])
    path = os.path.join(WORK, "runs", run_name(cond, gen, train, eta, U, stages, tag) + ".json")
    state = dict(last_flush=time.time())

    def on_point(model, done, s, p, loss, t0):
        lps: dict = {}
        pt = dict(total=done, stage=s, local=p, loss=loss, S=eval_S(model, sets, lps), C=eval_C(model, sets, lps), P=eval_P(model, sets, lps))
        if p == U:
            pt["train"] = eval_train(model)
        if done == 2 * U:
            pt["accS"] = eval_acc(model, sets, "accS")
        if done == total:
            pt["accS"] = pt.get("accS") or eval_acc(model, sets, "accS")
            pt["accC"] = eval_acc(model, sets, "accC")
        pt["seconds"] = time.time() - t0
        rec["points"].append(pt)
        if time.time() - state["last_flush"] > 90:
            j_save(path, rec)
            state["last_flush"] = time.time()

    meta = train_loop(cond, gen, train, eta, schedule, on_point, time_limit)
    meta.pop("model")
    meta.pop("sampler")
    rec.update(meta)
    if rec["status"] == "incomplete":
        rec["reason"] = "1 実行の上限を超過"
    if rec["points"] and "accS" in rec["points"][-1] and "accC" in rec["points"][-1]:
        rec["acc_index"] = acc_index(rec["points"][-1]["accS"], rec["points"][-1]["accC"])
    j_save(path, rec)
    return rec


def time_block(cond: Cond, idx: int, out: str, U: int = 600) -> None:
    torch.set_num_threads(1)
    t0 = time.time()
    sets = eval_sets()
    probe_sets()
    model = build_model(cond, 100, 100)
    t_setup = time.time() - t0
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.98))
    res = {}
    step = 0
    for s in range(len(TIME_STAGES)):
        sampler = StageSampler(500 + idx, 10 ** 9, "normal", tuple((n, 10 ** 9) for n in TIME_STAGES))
        blocks = []
        for _ in range(5):
            t = time.time()
            for _ in range(200):
                sampler.U = 10 ** 9
                docs, pairs, _st = _batch_at_stage(sampler, step, s)
                ids, lens = pad_batch(docs)
                z, _ = model(ids, lens, use_judge=True)
                loss = LS.l_text(z, ids)
                if pairs:
                    loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pairs])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1
            blocks.append((time.time() - t) / 200)
        res[TIME_STAGES[s]] = dict(blocks=blocks, median=statistics.median(blocks))
    te = time.time()
    eval_S(model, sets)
    t_eS1 = time.time() - te
    te = time.time()
    eval_S(model, sets)
    t_eS = time.time() - te
    te = time.time()
    eval_C(model, sets)
    t_eC1 = time.time() - te
    te = time.time()
    eval_C(model, sets)
    t_eC = time.time() - te
    te = time.time()
    eval_M(model, sets)
    t_eM1 = time.time() - te
    te = time.time()
    eval_M(model, sets)
    t_eM = time.time() - te
    te = time.time()
    eval_P(model, sets)
    eval_train(model)
    t_extra = time.time() - te
    te = time.time()
    eval_adapt(model, ("plain", "simple", "mid", "complex"))
    t_adapt = time.time() - te
    j_save(out, dict(cond=cond.name, index=idx, stages=res, t_setup=t_setup, t_eS=t_eS, t_eC=t_eC, t_eM=t_eM, t_adapt=t_adapt, t_extra=t_extra, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30))


def _batch_at_stage(sampler: StageSampler, step: int, stage_idx: int):
    sampler.U = 10 ** 9
    old = sampler.stage_index
    sampler.stage_index = lambda st, k=stage_idx: k
    try:
        return sampler.batch(step)
    finally:
        sampler.stage_index = old


def measure_time(cond: Cond, npar: int = 4) -> dict:
    outs, procs = [], []
    os.makedirs(os.path.join(WORK, "time"), exist_ok=True)
    for i in range(npar):
        out = os.path.join(WORK, "time", f"{cond.name}_np{npar}_{i}.json")
        outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "-m", "src.curriculum.run", "timeblock", cond.name, str(i), out], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    rs = [I.j_load(o) for o in outs]
    res = dict(cond=cond.name, npar=npar, t0=max(r["t_setup"] for r in rs), t_eS=max(r["t_eS"] for r in rs), t_eC=max(r["t_eC"] for r in rs), t_eM=max(r["t_eM"] for r in rs), t_adapt=max(r["t_adapt"] for r in rs), t_extra=max(r["t_extra"] for r in rs),
               peak_rss_gib=max(r["peak_rss_gib"] for r in rs), processes=rs)
    for s in TIME_STAGES:
        res["t_" + s] = max(r["stages"][s]["median"] for r in rs)
    return res


def t_total(tm: dict, U: int) -> tuple[float, int]:
    n_eval = 3 * (math.floor(math.log2(U / 100)) + 2)
    return tm["t0"] + U * (tm["t_plain"] + tm["t_simple"] + tm["t_complex"]) + n_eval * (tm["t_eS"] + tm["t_eC"]), n_eval


def derive_u(tm: dict, default: int = 7550, rho: float = 1.06, limit: float = 1800.0) -> dict:
    bound = limit / rho
    t_default, _ = t_total(tm, default)
    if t_default <= bound:
        u = default
    else:
        u = max(U for U in range(100, 40000, 50) if t_total(tm, U)[0] <= bound)
    t, n_eval = t_total(tm, u)
    return dict(U=u, n_eval=n_eval, T=t, bound=bound, T_at_default=t_default, default_kept=bool(u == default), rho=rho)


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    cmd = argv[0]
    if cmd == "timeblock":
        time_block(parse(argv[1]), int(argv[2]), argv[3])
    elif cmd == "time":
        res = measure_time(parse(argv[1]))
        res["derived"] = derive_u(res)
        j_save(argv[2] if len(argv) > 2 else os.path.join(REC, f"timing_{argv[1]}.json"), res)
        print(json.dumps(dict(t={k: res[k] for k in ("t0", "t_plain", "t_simple", "t_complex", "t_eS", "t_eC", "peak_rss_gib")}, derived=res["derived"])))
    elif cmd == "run":
        cond, gen, train, eta, U, stages = parse(argv[1]), int(argv[2]), int(argv[3]), float(argv[4]), int(argv[5]), int(argv[6])
        tag = argv[7] if len(argv) > 7 else ""
        r = run(cond, gen, train, eta, U, stages, tag)
        print(cond.name, gen, train, eta, U, stages, r["status"], round(r["seconds"]), round(r["peak_rss_gib"], 2), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
