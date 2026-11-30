"""工程 A0 の時間の測定 ( 並行 4 )。更新の実行を含み、1 段 1,000 更新と評価 1 点の時間を測る。"""
from __future__ import annotations

import os
import resource
import statistics
import subprocess
import sys
import time

import torch

from ..curriculum import run as R
from ..curriculum.cond import parse
from ..curriculum.sampler import StageSampler
from ..model.model import pad_batch
from ..r1.run import load_pairs
from ..run import ident as I
from ..train import losses as LS
from . import arms as A
from . import lossbd as LB
from . import run as RUN

STAGES = R.TIME_STAGES


def time_block(arm: str, idx: int, out: str) -> None:
    torch.set_num_threads(1)
    cond = parse(A.COND[arm])
    t0 = time.time()
    sets = R.eval_sets()
    R.probe_sets()
    R.adapt_sets()
    pairs = load_pairs()
    model = R.build_model(cond, 100, 100)
    t_setup = time.time() - t0
    params = list(model.scope_params()["概念"])
    opt = torch.optim.Adam(params, lr=1e-3, betas=(0.9, 0.98))
    res = {}
    step = 0
    for s in range(len(STAGES)):
        sampler = StageSampler(500 + idx, 10 ** 9, "normal", tuple((n, 10 ** 9) for n in STAGES))
        blocks = []
        for _ in range(5):
            t = time.time()
            for _ in range(200):
                docs, pr, _st = R._batch_at_stage(sampler, step, s)
                ids, lens = pad_batch(docs)
                z, _ = model(ids, lens, use_judge=True)
                loss = LS.l_text(z, ids)
                if pr:
                    loss = loss + LS.exchange_loss(model, [(tuple(a), tuple(b)) for a, b in pr])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1
            blocks.append((time.time() - t) / 200)
        res[STAGES[s]] = dict(blocks=blocks, median=statistics.median(blocks))
    comp = {}

    def timed(name, fn):
        fn()
        te = time.time()
        fn()
        comp[name] = time.time() - te

    timed("t_eS", lambda: R.eval_S(model, sets))
    timed("t_eC", lambda: R.eval_C(model, sets))
    timed("t_eM", lambda: R.eval_M(model, sets))
    timed("t_extra", lambda: (R.eval_P(model, sets), R.eval_train(model)))
    timed("t_adapt", lambda: RUN.adapt_eval(model, STAGES, None, 0, set()))
    timed("t_x", lambda: [LB.exchange_value(model, st) for st in STAGES])
    timed("t_pairs", lambda: [R.logprobs_ids(model, d["ids"]) for d in pairs.values()])
    te = time.time()
    RUN.point_cost_eval(model, sets, pairs, STAGES, True)
    t_point = time.time() - te
    te = time.time()
    RUN.point_cost_eval(model, sets, pairs, STAGES, True)
    t_point = min(t_point, time.time() - te)
    I.j_save(out, dict(arm=arm, index=idx, stages=res, t_setup=t_setup, components=comp, t_point=t_point, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30))


def measure(arm: str, npar: int = 4) -> dict:
    outs, procs = [], []
    os.makedirs(os.path.join(A.WORK, "time"), exist_ok=True)
    for i in range(npar):
        out = os.path.join(A.WORK, "time", f"{arm}_np{npar}_{i}.json")
        outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "-m", "src.r2.timing", "block", arm, str(i), out], cwd=I.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    rs = [I.j_load(o) for o in outs]
    res = dict(arm=arm, npar=npar, t0=max(r["t_setup"] for r in rs), t_point=max(r["t_point"] for r in rs), peak_rss_gib=max(r["peak_rss_gib"] for r in rs),
               components={k: max(r["components"][k] for r in rs) for k in rs[0]["components"]}, processes=rs)
    for s in STAGES:
        res["t_" + s] = max(r["stages"][s]["median"] for r in rs)
    return res


def t_run(tm: dict, u_m: int, n_eval: int = 32) -> float:
    return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"] + tm["t_complex"]) + u_m * tm["t_mid"] + n_eval * tm["t_point"]


def t_g0(tm: dict, u_m: int) -> float:
    """工程 A2 ( 評価つき、中間の終わりまで ) の見積り: 全評価 9 点 ( 単文の終わりと中間の段の 8 格子点 )、軽い評価 ( 現在の段の適合の標本だけ ) 15 点。"""
    return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"]) + u_m * tm["t_mid"] + 9 * tm["t_point"] + 15 * (tm["components"]["t_adapt"] / 4 + tm["components"]["t_x"] / 3)


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    if argv[0] == "block":
        time_block(argv[1], int(argv[2]), argv[3])
    elif argv[0] == "measure":
        tm = measure(argv[1])
        tm["T_run_7550"] = t_run(tm, A.U_M)
        tm["bound"] = 1800 / 1.06
        I.j_save(os.path.join(A.REC, f"timing_{argv[1]}.json"), tm)
        print({k: tm[k] for k in ("t0", "t_plain", "t_simple", "t_mid", "t_complex", "t_point", "T_run_7550", "bound", "peak_rss_gib")})


if __name__ == "__main__":
    main(sys.argv[1:])
