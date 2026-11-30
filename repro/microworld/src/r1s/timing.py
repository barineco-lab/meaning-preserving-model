"""工程 A0 の時間の測定 ( 並行 4 )。結び付け段の 1 更新の時間 t_B と評価 1 点の時間を測り、MMS の 1 実行の時間を式で見積る ( 仕様 第 9.1 節 )。"""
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
from . import run as RUN

STAGES = A.STAGE_ORDER


def point_cost_eval(model, sets, pairs) -> None:
    lps: dict = {}
    R.eval_S(model, sets, lps)
    R.eval_C(model, sets, lps)
    R.eval_P(model, sets, lps)
    R.eval_M(model, sets, lps)
    R.eval_train(model)
    for task, docs in pairs.items():
        R.logprobs_ids(model, docs["ids"])
    RUN.adapt_eval(model, STAGES, None, 0, set())
    for st in STAGES[1:]:
        RUN.exchange_value(model, st)


def time_block(idx: int, out: str) -> None:
    torch.set_num_threads(1)
    cond = parse("M1")
    t0 = time.time()
    sets = R.eval_sets()
    R.probe_sets()
    RUN.all_adapt_sets()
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
    point_cost_eval(model, sets, pairs)
    te = time.time()
    point_cost_eval(model, sets, pairs)
    t_point = time.time() - te
    I.j_save(out, dict(index=idx, stages=res, t_setup=t_setup, t_point=t_point, peak_rss_gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 30))


def measure(npar: int = 4) -> dict:
    outs, procs = [], []
    os.makedirs(os.path.join(A.WORK, "time"), exist_ok=True)
    for i in range(npar):
        out = os.path.join(A.WORK, "time", f"MMS_np{npar}_{i}.json")
        outs.append(out)
        procs.append(subprocess.Popen([sys.executable, "-m", "src.r1s.timing", "block", str(i), out], cwd=I.ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for p in procs:
        p.wait()
    rs = [I.j_load(o) for o in outs]
    res = dict(npar=npar, t0=max(r["t_setup"] for r in rs), t_point=max(r["t_point"] for r in rs), peak_rss_gib=max(r["peak_rss_gib"] for r in rs), processes=rs)
    for s in STAGES:
        res["t_" + s] = max(r["stages"][s]["median"] for r in rs)
    return res


def t_run(tm: dict, t_bind: float | None = None) -> float:
    """T = t0 + 7550 ( t_P + t_S + t_C ) + 3775 ( t_B + t_M ) + 33 t_pt。t_B を引数で替えられる ( 上界の確認用 )。"""
    tb = tm["t_bind"] if t_bind is None else t_bind
    return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"] + tm["t_complex"]) + A.U_BIND * (tb + tm["t_mid"]) + 33 * tm["t_point"]


def t_g1(tm: dict) -> float:
    """工程 A2 ( MMS、校正のシード、22,650 更新まで ) の見積り: 全評価 ( 15,100 以降の点 ) と軽い評価 ( それ以前の点 )。"""
    full = 1 + 1 + 6 + 2 + 1
    return tm["t0"] + A.U_STAGE * (tm["t_plain"] + tm["t_simple"]) + A.U_BIND * (tm["t_bind"] + tm["t_mid"]) + full * tm["t_point"] + 15 * (tm["t_point"] / 20)


def main(argv: list[str]) -> None:
    torch.set_num_threads(1)
    if argv[0] == "block":
        time_block(int(argv[1]), argv[2])
    elif argv[0] == "measure":
        tm = measure()
        tm["T_run"] = t_run(tm)
        tm["T_run_upper_tB_eq_tM"] = t_run(tm, tm["t_mid"])
        tm["bound"] = 1800 / 1.06
        tm["within"] = bool(tm["T_run_upper_tB_eq_tM"] <= tm["bound"])
        I.j_save(os.path.join(A.REC, "timing_MMS.json"), tm)
        print({k: tm[k] for k in ("t0", "t_plain", "t_simple", "t_bind", "t_mid", "t_complex", "t_point", "T_run", "T_run_upper_tB_eq_tM", "bound", "within", "peak_rss_gib")})


if __name__ == "__main__":
    main(sys.argv[1:])
