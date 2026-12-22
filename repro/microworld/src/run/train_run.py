"""1 実行 ( 比較条件、生成シード、学習シード ) の学習。段 1 と段 2 は ( 生成シード、学習シード ) ごとに一度だけ行い、保存して両条件が共有する。

この module は、学習の経路に属する。評価側の module ( src.eval, src.calib )、生成器、正解を import しない。
正解は読まず、評価用の問いの列に対する答えの位置の出力だけを保存する。
"""
from __future__ import annotations

import json
import math
import os
import pickle
import statistics
import time
from dataclasses import asdict

import torch

from ..checks import k1, k3, k11
from ..model.judgment import CANDIDATES
from ..model.model import Model, pad_batch
from ..train import losses as L
from ..train.acceptance import AcceptanceCycle, BUNDLE
from ..train.stages import StageTrainer, scope_hashes
from ..world import vocab as V
from . import device as D
from . import perturb as P
from . import predict as PR
from . import seal as S
from .config import PREREG, RunConfig, data_paths
from .resources import GIB, Phases, environment_record, peak_rss_bytes

ANSWER_SET = {V.ID[s] for s in V.ANSWERS}
STAGE_SCOPE = {1: "字義", 2: "文法", 3: "概念"}


def gate_of(name: str):
    for g in CANDIDATES:
        if g.name == name:
            return g
    raise KeyError(name)


def build_model(cfg: RunConfig, seed: int, kind: str | None = None) -> Model:
    kind = kind or cfg.cond
    gate = P.gate_for(kind, cfg.perturb, gate_of(cfg.gate))
    m = Model(kind, seed, gate=gate)
    P.apply(m, cfg.perturb)
    return m


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


@torch.no_grad()
def val_loss(model: Model, docs, use_judge: bool, batch: int = 50) -> float:
    tot, n = 0.0, 0
    model.eval()
    for s in range(0, len(docs), batch):
        ids, lens = pad_batch([list(d) for d in docs[s: s + batch]])
        z, _ = model(ids, lens, use_judge=use_judge)
        tot += float(L.l_text(z, ids)) * ids.shape[0]
        n += ids.shape[0]
    model.train()
    return tot / max(1, n)


def stage12_key(cfg: RunConfig) -> str:
    ptb = cfg.perturb if cfg.perturb in ("a_half", "b_double") else "none"
    return (f"g{cfg.gen_seed}_t{cfg.train_seed}_{cfg.device}_{ptb}_{cfg.data.tag()}_"
            f"s1-{cfg.stage1_updates}x{cfg.stage1_lr}_s2-{cfg.stage2_updates}x{cfg.stage2_lr}")


def ensure_stage12(cfg: RunConfig, data: dict, dev: torch.device, ph: Phases) -> dict:
    """段 1 と段 2 を一度だけ学習して保存する。K4 のハッシュ、K11、検証の損失、更新あたりの時間の中央値を併せて記録する。"""
    d = os.path.join(cfg.work_dir, "stage12")
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, stage12_key(cfg) + ".pt")
    if os.path.exists(path):
        c = torch.load(path, map_location="cpu", weights_only=False)
        c["cache_hit"] = True
        return c
    m = build_model(cfg, cfg.train_seed, kind="seed")
    m.to(dev)
    h0 = scope_hashes(m)
    out: dict = dict(cache_hit=False)
    times = {}
    for stage, (n, lr, seed) in {1: (cfg.stage1_updates, cfg.stage1_lr, cfg.train_seed),
                                 2: (cfg.stage2_updates, cfg.stage2_lr, cfg.train_seed + 1)}.items():
        tr = StageTrainer(m, data[f"stage{stage}"], lr, n, seed)
        ts: list[float] = []
        with ph.phase(f"stage{stage}"):
            for _ in range(n):
                t = time.perf_counter()
                tr.update(tr.loss())
                ts.append(time.perf_counter() - t)
        times[stage] = dict(updates=n, median_seconds=_median(ts), total_seconds=sum(ts))
        out[f"after{stage}"] = scope_hashes(m)
        if stage == 1:
            out["k11"] = k11.k11_rates(m.literal.Lam)
    out["init"] = h0
    out["times"] = times
    out["literal"] = {k: v.detach().cpu() for k, v in m.literal.state_dict().items()}
    out["grammar"] = {k: v.detach().cpu() for k, v in m.grammar.state_dict().items()}
    out["val"] = dict(stage2_L_text=val_loss(m, data["val2"].docs, use_judge=False))
    out["stage1_seconds_total"] = times[1]["total_seconds"]
    out["stage2_seconds_total"] = times[2]["total_seconds"]
    torch.save(out, path)
    return out


def locality(s12: dict, after3: dict) -> dict:
    """検査 K4: 段ごとに、段の範囲だけが書き換わる。"""
    def changed(a, b):
        return {k: a[k] != b[k] for k in a}
    c1 = changed(s12["init"], s12["after1"])
    c2 = changed(s12["after1"], s12["after2"])
    c3 = changed(s12["after2"], after3)
    def ok(c, own):
        return c[own] and all(not v for k, v in c.items() if k != own)
    return dict(stage1=ok(c1, "字義"), stage2=ok(c2, "文法"), stage3=ok(c3, "概念"),
                changed=dict(stage1=c1, stage2=c2, stage3=c3), pass_=bool(ok(c1, "字義") and ok(c2, "文法") and ok(c3, "概念")))


class _Counting:
    """段 3 の文書の消費数 ( 答えの記号を含む文書と、含まない文書 )。"""

    def __init__(self, tr: StageTrainer):
        self.n = self.n_ans = 0
        self.orig = tr.batcher.next
        self.docs = tr.data.docs
        tr.batcher.next = self.next

    def next(self):
        b = self.orig()
        for i in b:
            self.n += 1
            self.n_ans += int(any(t in ANSWER_SET for t in self.docs[i]))
        return b


def train_stage3(cfg: RunConfig, model: Model, data: dict, ph: Phases, t_start: float, scorer=None) -> tuple[AcceptanceCycle, StageTrainer, dict]:
    """段 3 を U 更新。受理の循環 ( 20 更新の束 ) を行う。停止条件: 時間、メモリ、STALL、非有限。"""
    tr = StageTrainer(model, data["stage3"], cfg.stage3_lr, cfg.stage3_updates, cfg.train_seed + 2)
    counter = _Counting(tr)
    cyc = AcceptanceCycle(tr, data["stage3"].acc_pairs, seed=cfg.train_seed + 3, enforce=(cfg.enforce_acceptance and not cfg.observe_only),
                          scorer=scorer)
    if cfg.observe_only:
        cyc.enforce = False
    info: dict = dict(status="complete", reason=None, checkpoints=[], bundle_seconds=[])
    deadline = cfg.max_seconds - cfg.reserve_seconds
    with ph.phase("stage3"):
        while tr.step_i < cfg.stage3_updates:
            t = time.perf_counter()
            res = cyc.run_bundle()
            info["bundle_seconds"].append(time.perf_counter() - t)
            if res == "stall":
                info.update(status="incomplete", reason="STALL ( 棄却が 5 回連続 )"); break
            if cyc.t.step_i and not all(torch.isfinite(p).all() for p in model.parameters()):
                info.update(status="incomplete", reason="非有限の母数"); break
            if time.perf_counter() - t_start > deadline:
                info.update(status="incomplete", reason=f"時間の上限 ( {cfg.max_seconds:.0f} 秒 )"); break
            if peak_rss_bytes() > cfg.max_rss_gib * GIB:
                info.update(status="incomplete", reason=f"常駐メモリの上限 ( {cfg.max_rss_gib} GiB )"); break
            if res == "accept" and cyc.st.accepted % cfg.recheck_every == 0 and len(cyc.st.listed) >= 1:
                info["checkpoints"].append(dict(bundle=cyc.st.bundles_total, **k3.recheck(model, cyc.pairs, cyc.st.listed)))
    info["docs_consumed"] = dict(total=counter.n, with_answer=counter.n_ans)
    return cyc, tr, info


def run_one(cfg: RunConfig, data: dict | None = None, scorer=None) -> dict:
    dev = D.setup(cfg.device)
    ph = Phases()
    t_start = time.perf_counter()
    token = S.verify_seal(cfg.seal_dir) if cfg.seal_dir else None       # 封印の後でなければ学習しない
    rec: dict = dict(run_id=cfg.run_id(), config=cfg.to_json(), seal=token.summary() if token else None,
                     environment=environment_record(cfg.device), status="running")
    if data is None:
        with open(data_paths(cfg.work_dir, cfg.gen_seed, cfg.data)[0], "rb") as f:
            data = pickle.load(f)
    s12 = ensure_stage12(cfg, data, dev, ph)
    rec["stage12"] = dict(cache_hit=s12["cache_hit"], times=s12.get("times"), k11=s12["k11"], val=s12["val"],
                          hashes=dict(init=s12["init"], after1=s12["after1"], after2=s12["after2"]),
                          stage12_seconds=s12["stage1_seconds_total"] + s12["stage2_seconds_total"])
    model = build_model(cfg, cfg.train_seed)
    model.literal.load_state_dict(s12["literal"])
    model.grammar.load_state_dict(s12["grammar"])
    model.to(dev)
    h_start = scope_hashes(model)
    rec["stage3_start_hashes"] = dict(字義=h_start["字義"], 文法=h_start["文法"])
    rec["stage3_start_hash_matches_stage2_end"] = bool(h_start["字義"] == s12["after2"]["字義"] and h_start["文法"] == s12["after2"]["文法"]) \
        if dev.type == "cpu" else None
    rec["params"] = model.n_params()
    cyc, tr, info = train_stage3(cfg, model, data, ph, t_start, scorer=scorer)
    rec["stage3"] = dict(updates_done=tr.step_i, **info, acceptance=cyc.summary(),
                         bundle_history=[asdict(r) for r in cyc.st.records])
    rec["k4"] = locality(s12, scope_hashes(model))
    # 最終状態での検査: 下限の遵守 ( 独立の実装 )、K1、検証の損失
    with ph.phase("checks"):
        listed = cyc.st.listed
        fin = k3.recheck(model, cyc.pairs, listed) if listed else dict(n=0, violations=0)
        rec["k3"] = dict(final=fin, checkpoints=info["checkpoints"], floor_ok=bool(fin["violations"] == 0))
        ids, lens = pad_batch([list(d) for d in data["val3"].docs[:8]])
        rec["k1"] = {k: v for k, v in k1.k1_all(model, ids, lens).items() if k in ("pass", "rename_all_internal_equal", "rename_logits_equal",
                                                                                   "position_independence", "causality", "no_backflow", "solver")}
        rec["val3_L_text"] = val_loss(model, data["val3"].docs, use_judge=True)
    # 評価用の問いへの出力 ( 正解は読まない )
    if cfg.eval_prefix_path and info["status"] == "complete":
        with ph.phase("predict"):
            if token is not None:
                prefix_name = f"prefix_g{cfg.gen_seed}"
                pf = token.bound_json(prefix_name, expected_path=cfg.eval_prefix_path)
            else:
                with open(cfg.eval_prefix_path) as f:
                    pf = json.load(f)
            out = PR.predict_prefixes(model, pf["prefixes"])
            out_path = os.path.join(cfg.work_dir, "outputs", f"{cfg.run_id()}.json")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(dict(run_id=cfg.run_id(), gen_seed=cfg.gen_seed, seal_manifest_sha256=token.manifest_sha256 if token else None,
                               ids=pf["ids"], **out), f)
            rec["outputs_path"] = out_path
            rec["outputs_finite"] = out["all_finite"]
    rec["status"] = info["status"]
    rec["reason"] = info["reason"]
    rec["resources"] = ph.report()
    if info["bundle_seconds"]:
        bs = info["bundle_seconds"]
        rec["resources"]["median_seconds_per_update_stage3"] = statistics.median(bs) / BUNDLE
    d = os.path.join(cfg.work_dir, "runs")
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, cfg.run_id() + ".json"), "w") as f:
        json.dump(rec, f, ensure_ascii=False, indent=2, default=float)
    ckpt = os.path.join(d, cfg.run_id() + ".pt")
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt)
    rec["checkpoint"] = ckpt
    return rec
