from __future__ import annotations

import json
import math
import os
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from ..eval import identify as ID
from ..model.model import ABSOLUTE, Model, pad_batch, set_default_device
from ..model.p1 import ModelP1
from ..train import losses as LS
from ..train.concept import ConceptTrainer
from ..train.stages import StageTrainer
from ..world import gen as G
from ..world import linked as L
from ..world import sampler as SM
from ..world import vocab as V
from ..world.learner_input import build_learner_input

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
WORK = os.path.join(ROOT, "work")
REC = os.path.join(ROOT, "records", "calibration")
ANS_IDS = [V.ID[a] for a in V.ANSWERS]
TOP_TIME = 1800.0
GRID_RATIO = math.sqrt(2)
def chosen_seed(task: str) -> int:
    p = os.path.join(ROOT, "records", "eval_check", "summary.json")
    if os.path.exists(p):
        v = j_load(p)["sets"].get(f"{task}|L1", {})
        if v.get("chosen_seed"):
            return int(v["chosen_seed"])
    return 100
ETA_GRID = [2.5e-4, 5e-4, 1e-3, 2e-3, 4e-3]


def grid(imax: int) -> list[int]:
    return [int(100 * 2 ** (i / 2)) for i in range(imax + 1)]


def j_load(path: str):
    return json.load(open(path))


def j_save(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, path)


_EVAL: dict = {}


def eval_items(gen_seed: int, task: str, variant: str = "") -> list[L.Item]:
    key = (gen_seed, task, variant)
    if key not in _EVAL:
        seed = chosen_seed(task) if gen_seed == 100 else gen_seed
        n = ID.N_EVAL
        _EVAL[key] = L.build_sets(random.Random(seed * 131 + sum(map(ord, task + variant))), task, variant, n, L.SPLIT_EVAL)
    return _EVAL[key]


def prefix_ids(it: L.Item) -> list[int]:
    return G.to_ids([t.surf for t in it.case.toks[: it.case.q_end + 1]])[:-1]


@torch.no_grad()
def answer_logprobs(model: Model, prefixes: list[list[int]], batch: int = 128) -> np.ndarray:
    model.eval()
    order = sorted(range(len(prefixes)), key=lambda i: len(prefixes[i]))
    out = np.zeros((len(prefixes), 4), dtype=np.float64)
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([prefixes[i] for i in idx])
        z, _ = model(ids, lens)
        last = z[torch.arange(len(idx)), lens - 1]
        lp = torch.log_softmax(last.double(), -1)[:, ANS_IDS]
        out[idx] = lp.cpu().numpy()
    model.train()
    return out


def o7_cells(task: str, items: list[L.Item], correct: np.ndarray) -> dict:
    ev = [(it, c) for it, c in zip(items, correct) if it.marked]
    sd = [ID.stratum_dist(task, it) for it, _ in ev]
    strata: dict = {}
    for x in sd:
        if x is not None:
            strata.setdefault(x[0], []).append(x[1])
    meds = {}
    for st, Ls in strata.items():
        L2 = sorted(Ls)
        med = L2[len(L2) // 2]
        if max(L2) == min(L2):
            continue
        meds[st] = med if max(L2) > med else med - 1
    cells: dict = {}
    for (it, c), x in zip(ev, sd):
        if x is None or x[0] not in meds:
            continue
        cell = cells.setdefault(x[0], [[0, 0], [0, 0]])
        j = 0 if x[1] <= meds[x[0]] else 1
        cell[j][0] += 1
        cell[j][1] += int(c)
    ntot = sum(c[0][0] + c[1][0] for c in cells.values())
    dbar = var = 0.0
    for st, (nr, fr) in cells.items():
        if nr[0] == 0 or fr[0] == 0:
            continue
        p1, p2 = nr[1] / nr[0], fr[1] / fr[0]
        om = (nr[0] + fr[0]) / ntot
        dbar += om * (p1 - p2)
        var += om * om * (p1 * (1 - p1) / nr[0] + p2 * (1 - p2) / fr[0])
    return dict(delta=dbar, w=1.645 * math.sqrt(var), strata=len(cells))


def evaluate(model: Model, gen_seed: int, variants: dict[str, tuple[str, ...]] | None = None) -> dict:
    out = {}
    for task in L.TASKS:
        for variant in (variants or {t: ("",) for t in L.TASKS})[task]:
            items = eval_items(gen_seed, task, variant)
            lp = answer_logprobs(model, [prefix_ids(it) for it in items])
            ans = np.array([L.ANS.index(it.ans) for it in items])
            marked = np.array([it.marked for it in items])
            ok = lp.argmax(1) == ans
            gmap: dict = {}
            gid = np.array([gmap.setdefault(it.group if task != "excl" else it.content, len(gmap)) for it in items])
            wrong = np.bincount(gid, weights=(~ok).astype(float), minlength=len(gmap))
            ce = float(-lp[np.arange(len(ans))[marked], ans[marked]].mean())
            smuggle = float(np.mean(np.isin(lp[~marked].argmax(1), [0, 1])))
            out[f"{task}|{variant or 'L1'}"] = dict(O1=ce, O2=float((wrong == 0).mean()), m=float(ok[marked].mean()), smuggle_unmarked=smuggle,
                                                   O7=o7_cells(task, items, ok), n_groups=len(gmap))
    return out


def stage_data(gen_seed: int):
    d1, p1 = G.gen_stage1(gen_seed, 3000)
    d2, p2 = G.gen_stage2(gen_seed, 12000)
    s1 = build_learner_input(1, [G.to_ids(d) for d in d1], [(G.to_ids(a), G.to_ids(b), "X1") for a, b in p1])
    s2 = build_learner_input(2, [G.to_ids(d) for d in d2], [(G.to_ids(a), G.to_ids(b), "X2") for a, b in p2])
    dv, pv = G.gen_stage2(gen_seed + 5000, 2000)
    val = build_learner_input(2, [G.to_ids(d) for d in dv], [(G.to_ids(a), G.to_ids(b), "X2") for a, b in pv])
    return s1, s2, val


@torch.no_grad()
def val_loss(model: Model, val) -> float:
    tot, n = 0.0, 0
    for s in range(0, len(val.docs), 100):
        ids, lens = pad_batch([list(d) for d in val.docs[s: s + 100]])
        z, _ = model(ids, lens, use_judge=False)
        tot += float(LS.l_text(z, ids)) * ids.shape[0]
        n += ids.shape[0]
    return tot / n


def train_stage12(gen_seed: int, train_seed: int, u2: int, u1: int = 2400, lr: float = 2e-3, position: str = ABSOLUTE):
    s1, s2, val = stage_data(gen_seed)
    m = Model("plain", train_seed, position=position)
    t1 = StageTrainer(m, s1, lr, u1, train_seed)
    for _ in range(u1):
        t1.update(t1.loss())
    t2 = StageTrainer(m, s2, lr, u2, train_seed + 1)
    for _ in range(u2):
        t2.update(t2.loss())
    return m, val_loss(m, val)


def stage12_path(gen_seed: int, train_seed: int, u2: int, position: str = ABSOLUTE) -> str:
    return os.path.join(WORK, "stage12", position, f"g{gen_seed}_t{train_seed}_u{u2}.pt")


def ensure_stage12(gen_seed: int, train_seed: int, u2: int, position: str = ABSOLUTE) -> dict:
    p = stage12_path(gen_seed, train_seed, u2, position)
    if not os.path.exists(p):
        m, vl = train_stage12(gen_seed, train_seed, u2, position=position)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        torch.save(dict(literal=m.literal.state_dict(), grammar=m.grammar.state_dict(), val_loss=vl), p)
    return torch.load(p, map_location="cpu")


def grammar_losses_for_seed(sd: int, imax: int = 12) -> dict:
    ns = grid(imax)
    s1, s2, val = stage_data(100)
    m0 = Model("plain", sd)
    t1 = StageTrainer(m0, s1, 2e-3, 2400, sd)
    for _ in range(2400):
        t1.update(t1.loss())
    lit = m0.literal.state_dict()
    out = {}
    for n in ns:
        m = Model("plain", sd)
        m.literal.load_state_dict(lit)
        t2 = StageTrainer(m, s2, 2e-3, n, sd + 1)
        for _ in range(n):
            t2.update(t2.loss())
        out[str(n)] = val_loss(m, val)
    return out


def derive_grammar_updates(per_seed: dict, imax: int = 12) -> dict:
    ns = grid(imax)
    losses = {n: [per_seed[sd][str(n)] for sd in sorted(per_seed)] for n in ns}
    rows, chosen = [], None
    for i, n in enumerate(ns):
        if i + 2 >= len(ns):
            break
        n2 = ns[i + 2]
        imp = statistics.mean(losses[n]) - statistics.mean(losses[n2])
        rng = max(losses[n2]) - min(losses[n2])
        rows.append(dict(n=n, n2=n2, improvement=imp, range_at_2n=rng, satisfied=bool(imp < rng)))
        if chosen is None and imp < rng:
            chosen = n
    return dict(grid=ns, losses={str(k): v for k, v in losses.items()}, rows=rows, chosen=chosen, seeds=sorted(per_seed))


def build_model(variant: str, train_seed: int, gen_seed: int, u2: int) -> Model:
    m = ModelP1(train_seed) if variant == "P1" else Model("plain", train_seed)
    st = ensure_stage12(gen_seed, train_seed, u2)
    m.literal.load_state_dict(st["literal"])
    m.grammar.load_state_dict(st["grammar"])
    return m


def weights_for(name: str) -> dict | None:
    return SM.weights_c2() if name == "P1_c2" else None


def run(name: str, gen_seed: int, train_seed: int, eta: float, imax: int, u2: int, tag: str = "", variants_at_end: bool = True) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    mode = name if name in ("N1", "N2", "N3", "W1") else "normal"
    mvar = "P1" if name.startswith("P1") else "plain"
    model = build_model(mvar, train_seed, gen_seed, u2)
    sampler = SM.UpdateSampler(gen_seed * 1000 + train_seed, weights=weights_for(name), mode=mode)
    tr = ConceptTrainer(model, sampler, eta)
    gr = grid(imax)
    rec = dict(name=name, gen_seed=gen_seed, train_seed=train_seed, eta=eta, u2=u2, grid=gr, points=[], status="running", loss_curve=[])
    path = os.path.join(WORK, "runs", f"{name}{tag}_g{gen_seed}_t{train_seed}_e{eta:g}.json")
    gi = 0
    t_eval = 0.0
    last_flush = time.time()
    while tr.step_i < gr[-1]:
        info = tr.update()
        if tr.step_i % 200 == 0:
            rec["loss_curve"].append((tr.step_i, info["L_text"], info["L_X3"]))
        if gi < len(gr) and tr.step_i == gr[gi]:
            te = time.time()
            ev = evaluate(model, gen_seed)
            t_eval += time.time() - te
            rec["points"].append(dict(g=tr.step_i, eval=ev, exposure=sampler.exposure.summary(), seconds=time.time() - t0))
            gi += 1
            rec["elapsed"] = time.time() - t0
            if time.time() - last_flush > 60:
                j_save(path, rec)
                last_flush = time.time()
        if imax <= 14 and time.time() - t0 > TOP_TIME + 60:
            rec["status"] = "incomplete"
            rec["reason"] = "1 実行の上限 1,800 秒を超過"
            break
    else:
        rec["status"] = "complete"
    rec["seconds"] = time.time() - t0
    rec["t_eval_total"] = t_eval
    if rec["status"] == "complete" and variants_at_end:
        rec["level3_final"] = evaluate(model, gen_seed, {"zen": ("V1", "V2", "V3"), "excl": ("V1", "V3"), "ref": ("V1", "V2")})
    j_save(path, rec)
    return rec


def time_block(npar_index: int, out: str, gen_seed: int = 100) -> None:
    torch.set_num_threads(1)
    t0 = time.time()
    model = Model("plain", 100 + npar_index)
    sampler = SM.UpdateSampler(777 + npar_index)
    tr = ConceptTrainer(model, sampler, 1e-3)
    t_setup = time.time() - t0
    blocks = []
    for _ in range(5):
        t = time.time()
        for _ in range(200):
            tr.update()
        blocks.append((time.time() - t) / 200)
    t_gen = time.time()
    evaluate(model, gen_seed)
    t_eval_first = time.time() - t_gen
    te = time.time()
    evaluate(model, gen_seed)
    t_eval = time.time() - te
    pairs = [sampler.batch(10_000 + i)[1][0] for i in range(64)]
    tb = time.time()
    LS.pair_scores(model, [(tuple(a), tuple(b)) for a, b in pairs])
    t_bundle = time.time() - tb
    j_save(out, dict(index=npar_index, blocks=blocks, median=statistics.median(blocks), t_setup=t_setup + t_eval_first - t_eval, t_eval=t_eval, t_bundle=t_bundle))


def measure_time(npar: int) -> dict:
    outs = []
    procs = []
    for i in range(npar):
        out = os.path.join(WORK, "time", f"npar{npar}_{i}.json")
        outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "-m", "src.run.ident", "timeblock", str(i), out], cwd=ROOT,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    rs = [j_load(o) for o in outs]
    t_u = max(r["median"] for r in rs)
    return dict(npar=npar, t_u=t_u, throughput=npar / t_u, t_setup=max(r["t_setup"] for r in rs), t_eval=max(r["t_eval"] for r in rs),
                t_bundle=max(r["t_bundle"] for r in rs), processes=rs)


def decide_grid(t0: float, t_u: float, t_e: float) -> dict:
    best = -1
    for i in range(0, 40):
        g = grid(i)
        T = t0 + g[-1] * t_u + len(g) * t_e
        if T <= TOP_TIME:
            best = i
    gr = grid(best)
    return dict(imax=best, u_top=gr[-1], grid=gr, predicted_seconds=t0 + gr[-1] * t_u + len(gr) * t_e)


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    cmd = argv[0]
    if cmd == "timeblock":
        time_block(int(argv[1]), argv[2])
    elif cmd == "time":
        res = {n: measure_time(n) for n in (1, 2, 4)}
        for n, r in res.items():
            r["t_u_with_bundle"] = r["t_u"] + r["t_bundle"] / 20
        best = max(res, key=lambda n: res[n]["npar"] / res[n]["t_u_with_bundle"])
        r = res[best]
        dec = decide_grid(r["t_setup"] + 5.0, r["t_u_with_bundle"], r["t_eval"])
        j_save(os.path.join(REC, "timing.json"), dict(by_npar=res, chosen_npar=best, grid=dec))
        print(json.dumps(dict(chosen=best, grid=dec, t_u={n: res[n]["t_u_with_bundle"] for n in res}), ensure_ascii=False))
    elif cmd == "stage12":
        ensure_stage12(int(argv[1]), int(argv[2]), int(argv[3]), argv[4] if len(argv) > 4 else ABSOLUTE)
    elif cmd == "grammar_seed":
        sd = int(argv[1])
        j_save(os.path.join(WORK, "grammar", f"seed{sd}.json"), grammar_losses_for_seed(sd))
    elif cmd == "grammar_agg":
        per = {sd: j_load(os.path.join(WORK, "grammar", f"seed{sd}.json")) for sd in range(100, 106)}
        r = derive_grammar_updates(per)
        j_save(os.path.join(REC, "grammar_updates.json"), r)
        print(json.dumps(dict(chosen=r["chosen"], rows=r["rows"]), ensure_ascii=False))
    elif cmd == "run":
        name, gs, ts, eta, imax, u2 = argv[1], int(argv[2]), int(argv[3]), float(argv[4]), int(argv[5]), int(argv[6])
        r = run(name, gs, ts, eta, imax, u2, tag=argv[7] if len(argv) > 7 else "")
        print(name, gs, ts, eta, r["status"], round(r["seconds"]), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
