"""Stage 1A training / replay runners for Candidate 1 checkpoints and Candidate 6 bind extension.

All runs use the exact sealed `curriculum.run.train_loop` without modifying any sealed module.
Checkpoints and logs are saved under `work/stage1a/`.
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch

from ..curriculum import run as R
from ..curriculum.cond import parse
from ..r1.run import concept_hash
from ..r1s import arms as A1S
from ..r1s import g1res as G1R
from ..r1s import level as LV1S
from ..r1s import run as R1S
from ..r2 import arms as A2
from ..r2 import level as LV
from ..r2 import lossbd as LB
from ..run import ident as I

ROOT = I.ROOT
WORK = os.path.join(ROOT, "work", "stage1a")
CKPT_DIR = os.path.join(WORK, "ckpt")
RUNS_DIR = os.path.join(WORK, "runs")
REC_DIR = os.path.join(ROOT, "records", "stage1a-diagnostics")

U_STAGE = A2.U_STAGE  # 7550
U_EXT = 7550
ETA = A2.ETA
CALIB = A2.CALIB  # (100, 100)

# Exact recorded SHA-256 prefixes / full hashes from sealed R2 and R1s runs for g=100, t=100.
EXPECTED_HASHES = {
    "MM_diag": {
        "fixed": "8b30b51f32be428c",
        7550: "e49a9d58b7e5",
        15100: "1c1148687c10",
        22650: "471281dec17c",
    },
    "MMU_diag": {
        "fixed": "8b30b51f32be428c",
        7550: "59465a00cf0d",
        15100: "07afdb78f405",
        22650: "888793721262",
    },
    "MMS_ext7550": {
        "fixed": "8b30b51f32be428c",
        7550: "e49a9d58b7e5",
        15100: "1c1148687c10",
        18875: "6e132de4f1d0",
    },
}

BIND_EXT_LOCAL_GRID = (
    100, 200, 400, 800, 1200, 1600, 2000, 2400, 2800, 3200,
    3775, 4200, 4600, 5000, 5400, 5800, 6200, 6600, 7000, 7550,
)


def schedule_for(name: str) -> tuple[tuple[str, int], ...]:
    if name in ("MM_diag", "MMU_diag"):
        return (("plain", U_STAGE), ("simple", U_STAGE), ("mid", U_EXT))
    if name == "MMS_ext7550":
        return (("plain", U_STAGE), ("simple", U_STAGE), ("bind", U_EXT))
    raise ValueError(f"Unknown Stage 1A run name: {name!r}")


def cond_for(name: str):
    if name == "MMU_diag":
        return parse("M1U")
    return parse("M1")


def points_for(name: str) -> list[tuple[int, int, int]]:
    sch = schedule_for(name)
    if name in ("MM_diag", "MMU_diag"):
        return [(7550, 0, 7550), (15100, 1, 7550), (22650, 2, 7550)]
    if name == "MMS_ext7550":
        pts = [(7550, 0, 7550), (15100, 1, 7550)]
        offset = 2 * U_STAGE
        for p in BIND_EXT_LOCAL_GRID:
            pts.append((offset + p, 2, p))
        return pts
    raise ValueError(f"Unknown Stage 1A run name: {name!r}")


def ckpt_path(name: str, total: int, gen: int = CALIB[0], train: int = CALIB[1]) -> str:
    return os.path.join(CKPT_DIR, f"{name}_g{gen}_t{train}_step{total}.pt")


def save_ckpt(model, name: str, total: int, gen: int, train: int) -> str:
    os.makedirs(CKPT_DIR, exist_ok=True)
    path = ckpt_path(name, total, gen, train)
    torch.save(
        dict(
            name=name,
            total=total,
            gen=gen,
            train=train,
            cond=cond_for(name).name,
            hash_fixed=R.fixed_hash(model),
            hash_concept=concept_hash(model),
            state_dict=model.state_dict(),
        ),
        path,
    )
    return path


def role_breakdown(lp: np.ndarray, es) -> dict:
    pred = lp.argmax(1)
    y = es.y
    mk = es.marked
    roles = np.array([it.role for it in es.items])
    out = {}
    for role in sorted(set(roles.tolist())):
        for m_val, m_label in ((True, "marked"), (False, "unmarked")):
            sel = (roles == role) & (mk == m_val)
            if sel.sum() == 0:
                continue
            nll = -lp[sel, y[sel]]
            out[f"{role}|{m_label}"] = dict(
                n=int(sel.sum()),
                acc=float((pred[sel] == y[sel]).mean()),
                loss=float(nll.mean()),
            )
    return out


def eval_bind_ref_layers(model, es_mid_ref) -> dict:
    lp = R.logprobs(model, es_mid_ref)
    pred = lp.argmax(1)
    role = np.array([it.role for it in es_mid_ref.items])
    nev = np.array([len(it.meta["seq"]) for it in es_mid_ref.items])
    lv = LV.layer_values(pred, es_mid_ref.y, role, es_mid_ref.marked)
    ev = LV1S.event_count_values(pred, es_mid_ref.y, role, es_mid_ref.marked, nev)
    return dict(layers=lv, events=ev)


def marker_only_nll_bound(es) -> float:
    tot = 0.0
    for m in (True, False):
        sel = es.marked == m
        cnt = np.bincount(es.y[sel], minlength=4).astype(float)
        p = cnt[cnt > 0] / cnt.sum()
        tot += float(sel.sum()) * float(-(p * np.log(p)).sum())
    return tot / len(es.y)


def run_one(name: str, gen: int = CALIB[0], train: int = CALIB[1], time_limit: float = 2400.0) -> dict:
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(RUNS_DIR, exist_ok=True)
    cond = cond_for(name)
    sch = schedule_for(name)
    pts = points_for(name)
    save_steps = {15100, 22650} if name != "MMS_ext7550" else {15100, 18875, 22650}

    # Save step-0 checkpoint before any concept updates (frozen literal+grammar, init concept).
    m0 = R.build_model(cond, gen, train)
    h_fixed_0 = R.fixed_hash(m0)
    exp = EXPECTED_HASHES.get(name, {}) if (gen, train) == CALIB else {}
    if "fixed" in exp:
        assert h_fixed_0.startswith(exp["fixed"]), f"hash_fixed mismatch: {h_fixed_0} vs {exp['fixed']}"
    save_ckpt(m0, name, 0, gen, train)
    del m0

    sets = R.eval_sets()
    adapt_all = R1S.all_adapt_sets()
    tau = I.j_load(os.path.join(A2.R1_REC, "tau.json"))
    bind_ref_floor = marker_only_nll_bound(adapt_all[("bind", "ref")])
    mid_ref_floor = marker_only_nll_bound(adapt_all[("mid", "ref")])

    rec = dict(
        name=name,
        cond=cond.name,
        gen=gen,
        train=train,
        eta=ETA,
        schedule=sch,
        tau={t: tau[t]["tau"] for t in A2.TASKS if t in tau},
        marker_only_nll_bound=dict(bind_ref=bind_ref_floor, mid_ref=mid_ref_floor),
        status="running",
        hash_checks={},
        points=[],
    )
    out_path = os.path.join(RUNS_DIR, f"{name}_g{gen}_t{train}.json")
    state = dict(last_flush=time.time())

    def on_point(model, done, s, p, loss, t0):
        stage = sch[s][0]
        hc = concept_hash(model)
        if done in exp:
            ok = hc.startswith(exp[done])
            rec["hash_checks"][str(done)] = dict(expected_prefix=exp[done], actual=hc, match=ok)
            assert ok, f"hash_concept mismatch at {name} step {done}: {hc} vs {exp[done]}"
        if done in save_steps:
            save_ckpt(model, name, done, gen, train)

        pt = dict(
            total=done,
            stage=s,
            stage_name=stage,
            local=p,
            loss=loss,
            hash_concept=hc,
            adapt={},
        )
        if name == "MMS_ext7550":
            eval_stages = (stage,) if done not in (15100, 18875, 22650) else tuple(dict.fromkeys(["simple", "bind", "mid"]))
            for st in eval_stages:
                for t in A2.TASKS:
                    es = adapt_all[(st, t)]
                    lp, bd = LB.adapt_pass(model, es)
                    ok = lp.argmax(1) == es.y
                    nll = -lp[np.arange(len(es.y)), es.y]
                    mk = es.marked
                    entry = dict(
                        n=int(len(ok)),
                        acc=float(ok.mean()),
                        acc_marked=float(ok[mk].mean()),
                        acc_unmarked=float(ok[~mk].mean()),
                        loss=float(nll.mean()),
                        n_marked=int(mk.sum()),
                        breakdown=bd,
                    )
                    if t == "ref" and st in ("bind", "mid"):
                        entry["by_role"] = role_breakdown(lp, es)
                    pt["adapt"][f"{st}|{t}"] = entry
            if stage == "bind" or done == 15100:
                pt["Sm_ref"] = eval_bind_ref_layers(model, sets["M"]["ref"])
        else:
            eval_stages = ("plain",) if done == 7550 else (("simple",) if done == 15100 else ("simple", "mid"))
            for st in eval_stages:
                for t in A2.TASKS:
                    es = adapt_all[(st, t)]
                    lp, bd = LB.adapt_pass(model, es)
                    ok = lp.argmax(1) == es.y
                    nll = -lp[np.arange(len(es.y)), es.y]
                    mk = es.marked
                    entry = dict(
                        n=int(len(ok)),
                        acc=float(ok.mean()),
                        acc_marked=float(ok[mk].mean()),
                        acc_unmarked=float(ok[~mk].mean()),
                        loss=float(nll.mean()),
                        n_marked=int(mk.sum()),
                        breakdown=bd,
                    )
                    if t == "ref" and st == "mid":
                        entry["by_role"] = role_breakdown(lp, es)
                    pt["adapt"][f"{st}|{t}"] = entry
            if done in (15100, 22650):
                pt["Sm_ref"] = eval_bind_ref_layers(model, sets["M"]["ref"])

        pt["seconds"] = time.time() - t0
        rec["points"].append(pt)
        if time.time() - state["last_flush"] > 60:
            R.j_save(out_path, rec)
            state["last_flush"] = time.time()
        print(
            f"[{name}] step={done} ({stage}:{p}) hc={hc[:10]} "
            + " ".join(f"{k}={v['acc']:.4f}(L={v['loss']:.4f})" for k, v in pt["adapt"].items() if k.endswith("|ref")),
            flush=True,
        )
        return None

    meta = R.train_loop(cond, gen, train, ETA, sch, on_point, time_limit, max_steps=None, points=pts)
    model = meta.pop("model")
    meta.pop("sampler")
    meta.pop("plain_content_counts", None)
    rec.update(meta)
    rec["hash_fixed"] = R.fixed_hash(model)
    R.j_save(out_path, rec)
    print(f"[{name}] DONE status={rec['status']} sec={rec['seconds']:.1f} rss={rec['peak_rss_gib']:.2f}GiB", flush=True)
    return rec


def main(argv: list[str]) -> None:
    name = argv[0]
    gen = int(argv[1]) if len(argv) > 1 else CALIB[0]
    train = int(argv[2]) if len(argv) > 2 else CALIB[1]
    run_one(name, gen, train)


if __name__ == "__main__":
    main(sys.argv[1:])
