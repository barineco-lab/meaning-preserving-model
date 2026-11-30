from __future__ import annotations

import json
import os
import random
import resource
import statistics
import subprocess
import sys
import time

import numpy as np
import torch

from ..model.learners import FLAG_CHANNELS, Learner
from ..model.judgment import CANDIDATES
from ..model.model import pad_batch
from ..reader import flags as FL
from ..reader.tables import get_tables
from ..train.concept import lr_constant
from ..world import gen as G
from ..world import linked as L
from ..world import sampler as SM
from . import ident as I

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work")
REC0 = os.path.join(ROOT, "records", "stage0")
BATCH = 16
U2 = 1131
TASKS = L.TASKS
_FLAG_CACHE: dict = {}


def mem_available_gib() -> float:
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.split("\n")
    page = int(out[0].split("page size of")[1].split("bytes")[0])
    pages = 0
    for line in out:
        if line.startswith(("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")):
            pages += int(line.split(":")[1].strip().rstrip("."))
    return pages * page / 2 ** 30


def peak_rss_gib() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30


def prefix_toks(it: L.Item) -> list[str]:
    return [t.surf for t in it.case.toks[: it.case.q_end + 1]]


def item_flags(it: L.Item, names: tuple[str, ...], cache: bool = False) -> np.ndarray:
    if not cache:
        return FL.select(FL.flag_matrix(get_tables(), prefix_toks(it)), names)
    key = (id(it), names)
    if key not in _FLAG_CACHE:
        _FLAG_CACHE[key] = (it, FL.select(FL.flag_matrix(get_tables(), prefix_toks(it)), names))
    return _FLAG_CACHE[key][1]


def flag_batch(items: list[L.Item], names: tuple[str, ...], T: int, cache: bool = False) -> torch.Tensor:
    out = np.zeros((len(items), T, len(names)), dtype=np.float32)
    for i, it in enumerate(items):
        f = item_flags(it, names, cache)
        n = min(len(f) - 1, T)
        out[i, :n] = f[:n]
    return torch.from_numpy(out)


class DirectSampler:

    def __init__(self, seed: int, mode: str = "normal"):
        self.seed, self.mode = seed, mode

    def batch(self, step: int) -> list[tuple[L.Item, str]]:
        rng = SM.update_rng(self.seed, step, "direct")
        out = []
        for i in range(BATCH):
            task = TASKS[(step * BATCH + i) % 3]
            while True:
                gk, items = L.GROUP_FN[task](rng, "")
                if L.split_of_content(items[0].content) == L.SPLIT_TRAIN:
                    break
            nq = L.QUESTIONS[task]
            marked0 = rng.random() < 0.5
            qa = rng.randrange(nq)
            ans = items[qa * 2 + (0 if marked0 else 1)].ans
            render = marked0 if self.mode != "NC1" else rng.random() < 0.5
            qb = qa if self.mode != "NC2" else rng.randrange(nq)
            out.append((items[qb * 2 + (0 if render else 1)], ans))
        return out


def train_probe(per_task: int = 1000) -> dict[str, list[L.Item]]:
    out = {}
    for t in TASKS:
        rng = random.Random(777 + len(t))
        its = [it for it in L.build_sets(rng, t, "", per_task, L.SPLIT_TRAIN) if it.marked]
        out[t] = its[:per_task]
    return out


@torch.no_grad()
def logprobs(model: Learner, items: list[L.Item], batch: int = 128) -> np.ndarray:
    model.eval()
    pre = [I.prefix_ids(it) for it in items]
    order = sorted(range(len(pre)), key=lambda i: len(pre[i]))
    out = np.zeros((len(pre), 4))
    for s in range(0, len(order), batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([pre[i] for i in idx])
        if model.flag_names:
            model.flags = flag_batch([items[i] for i in idx], model.flag_names, ids.shape[1], True)
        z, _ = model(ids, lens)
        last = z[torch.arange(len(idx)), lens - 1]
        out[idx] = torch.log_softmax(last.double(), -1)[:, I.ANS_IDS].cpu().numpy()
    model.train()
    return out


def evaluate(model: Learner, gen_seed: int, probe: dict | None = None) -> dict:
    res = {}
    for task in TASKS:
        items = I.eval_items(gen_seed, task)
        lp = logprobs(model, items)
        ans = np.array([L.ANS.index(it.ans) for it in items])
        marked = np.array([it.marked for it in items])
        ok = lp.argmax(1) == ans
        gmap: dict = {}
        gid = np.array([gmap.setdefault(it.group if task != "excl" else it.content, len(gmap)) for it in items])
        wrong = np.bincount(gid, weights=(~ok).astype(float), minlength=len(gmap))
        ce = float(-lp[np.arange(len(ans))[marked], ans[marked]].mean())
        r = dict(O1=ce, O2=float((wrong == 0).mean()), m=float(ok[marked].mean()))
        if probe is not None:
            pi = probe[task]
            plp = logprobs(model, pi)
            r["train_m"] = float((plp.argmax(1) == np.array([L.ANS.index(it.ans) for it in pi])).mean())
        res[f"{task}|L1"] = r
    return res


LEVEL3 = dict(zen="V3", excl="V1", ref="V1")


def evaluate_level3(model: Learner, gen_seed: int) -> dict:
    res = {}
    for task, var in LEVEL3.items():
        items = I.eval_items(gen_seed, task, var)
        lp = logprobs(model, items)
        ans = np.array([L.ANS.index(it.ans) for it in items])
        marked = np.array([it.marked for it in items])
        ok = lp.argmax(1) == ans
        gmap: dict = {}
        gid = np.array([gmap.setdefault(it.group if task != "excl" else it.content, len(gmap)) for it in items])
        wrong = np.bincount(gid, weights=(~ok).astype(float), minlength=len(gmap))
        res[f"{task}|{var}"] = dict(O1=float(-lp[np.arange(len(ans))[marked], ans[marked]].mean()), O2=float((wrong == 0).mean()), m=float(ok[marked].mean()))
    return res


def make_learner(kind: str, s: int, train_seed: int, gen_seed: int, gate: int = 0) -> Learner:
    m = Learner(kind, train_seed, s, CANDIDATES[gate])
    st = I.ensure_stage12(gen_seed, train_seed, U2)
    m.literal.load_state_dict(st["literal"])
    m.grammar.load_state_dict(st["grammar"])
    m.freeze_shared()
    return m


def loss_on(model: Learner, samples: list[tuple[L.Item, str]]) -> torch.Tensor:
    if model.learner == "L2" and len(samples) > 4:
        order = sorted(range(len(samples)), key=lambda i: len(I.prefix_ids(samples[i][0])))
        n = len(samples)
        chunks = [order[: n // 3], order[n // 3: 2 * n // 3], order[2 * n // 3:]]
        return sum(_loss_chunk(model, [samples[i] for i in c]) * len(c) for c in chunks) / n
    return _loss_chunk(model, samples)


def _loss_chunk(model: Learner, samples: list[tuple[L.Item, str]]) -> torch.Tensor:
    items = [x[0] for x in samples]
    pre = [I.prefix_ids(it) for it in items]
    ids, lens = pad_batch(pre)
    if model.flag_names:
        model.flags = flag_batch(items, model.flag_names, ids.shape[1])
    z, _ = model(ids, lens)
    last = z[torch.arange(len(items)), lens - 1]
    y = torch.tensor([I.ANS_IDS[L.ANS.index(x[1])] for x in samples])
    return torch.nn.functional.cross_entropy(last, y)


def grid(imax: int) -> list[int]:
    return I.grid(imax)


def run(kind: str, s: int, gen_seed: int, train_seed: int, eta: float, imax: int, gate: int = 0, tag: str = "", final_only: bool = False,
        control: str = "", time_limit: float | None = None) -> dict:
    torch.set_num_threads(1)
    t0 = time.time()
    model = make_learner(kind, s, train_seed, gen_seed, gate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=eta, betas=(0.9, 0.98), eps=1e-8)
    sampler = DirectSampler(gen_seed * 1000 + train_seed, control or "normal")
    probe = train_probe()
    gr = grid(imax)
    name = f"{kind}{s if kind in ('L1a', 'L1b') else ''}{control}{tag}"
    rec = dict(learner=kind, s=s, control=control, gen_seed=gen_seed, train_seed=train_seed, eta=eta, gate=gate, grid=gr, points=[], status="running",
               n_params=sum(p.numel() for p in params), final_only=final_only)
    path = os.path.join(WORK, "direct", f"{name}_g{gen_seed}_t{train_seed}_e{eta:g}_c{gate}.json")
    t_eval, gi, step = 0.0, 0, 0
    last_flush = time.time()
    while step < gr[-1]:
        loss = loss_on(model, sampler.batch(step))
        for g in opt.param_groups:
            g["lr"] = lr_constant(step, eta)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        step += 1
        if gi < len(gr) and step == gr[gi]:
            if (not final_only) or step == gr[-1]:
                te = time.time()
                ev = evaluate(model, gen_seed, probe)
                t_eval += time.time() - te
                rec["points"].append(dict(g=step, eval=ev, seconds=time.time() - t0, loss=float(loss)))
            gi += 1
            rec["elapsed"] = time.time() - t0
            if time.time() - last_flush > 60:
                I.j_save(path, rec)
                last_flush = time.time()
        if time_limit and time.time() - t0 > time_limit:
            rec["status"] = "incomplete"
            break
    else:
        rec["status"] = "complete"
    if rec["status"] == "complete":
        te = time.time()
        rec["level3_final"] = evaluate_level3(model, gen_seed)
        t_eval += time.time() - te
    rec["seconds"] = time.time() - t0
    rec["t_eval_total"] = t_eval
    rec["peak_rss_gib"] = peak_rss_gib()
    I.j_save(path, rec)
    return rec


def timeblock(kind: str, s: int, idx: int, out: str, gen_seed: int = 100, gate: int = 0) -> None:
    torch.set_num_threads(1)
    t0 = time.time()
    model = make_learner(kind, s, 100 + idx, gen_seed, gate)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.98))
    sampler = DirectSampler(500 + idx)
    t_setup = time.time() - t0
    blocks, step = [], 0
    for _ in range(5):
        t = time.time()
        for _ in range(200):
            loss = loss_on(model, sampler.batch(step))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            step += 1
        blocks.append((time.time() - t) / 200)
    probe = train_probe()
    tf = time.time()
    evaluate(model, gen_seed, probe)
    t_first = time.time() - tf
    te = time.time()
    evaluate(model, gen_seed, probe)
    t_eval = time.time() - te
    I.j_save(out, dict(index=idx, blocks=blocks, median=statistics.median(blocks), t_setup=t_setup + t_first - t_eval, t_eval=t_eval,
                       peak_rss_gib=peak_rss_gib(), kind=kind, s=s))


def measure_time(kind: str, s: int, npar: int, gate: int = 0) -> dict:
    outs, procs = [], []
    for i in range(npar):
        out = os.path.join(WORK, "time0", f"{kind}{s}_np{npar}_{i}.json")
        outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "-m", "src.run.direct", "timeblock", kind, str(s), str(i), out, str(gate)], cwd=ROOT,
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    rs = [I.j_load(o) for o in outs]
    return dict(kind=kind, s=s, npar=npar, t_u=max(r["median"] for r in rs), t_setup=max(r["t_setup"] for r in rs), t_eval=max(r["t_eval"] for r in rs),
                peak_rss_gib=max(r["peak_rss_gib"] for r in rs), processes=rs)


def main(argv: list[str]) -> None:
    cmd = argv[0]
    if cmd == "timeblock":
        timeblock(argv[1], int(argv[2]), int(argv[3]), argv[4], gate=int(argv[5]) if len(argv) > 5 else 0)
    elif cmd == "run":
        kind, s, gs, ts, eta, imax = argv[1], int(argv[2]), int(argv[3]), int(argv[4]), float(argv[5]), int(argv[6])
        gate = int(argv[7]) if len(argv) > 7 else 0
        fo = (argv[8] == "final") if len(argv) > 8 else False
        ctl = argv[9] if len(argv) > 9 else ""
        r = run(kind, s, gs, ts, eta, imax, gate, final_only=fo, control=ctl)
        print(kind, s, gs, ts, eta, r["status"], round(r["seconds"]), round(r["peak_rss_gib"], 2), flush=True)
    elif cmd == "time":
        kind, s, npar = argv[1], int(argv[2]), int(argv[3])
        r = measure_time(kind, s, npar)
        print(json.dumps(dict(kind=kind, s=s, npar=npar, t_u=r["t_u"], t_eval=r["t_eval"], t_setup=r["t_setup"], rss=r["peak_rss_gib"])), flush=True)
        I.j_save(os.path.join(WORK, "time0", f"summary_{kind}{s}_np{npar}.json"), r)


if __name__ == "__main__":
    main(sys.argv[1:])
