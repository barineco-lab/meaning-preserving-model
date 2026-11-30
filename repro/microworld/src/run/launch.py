"""実行の起動口: 主実行 12 実行、K5 の基準の実行と摂動の実行、K6 の用量反応の実行。順に実行する ( 並行実行は行わない )。

データの作成 ( 生成器 ) と学習 ( train_run ) は別の段で行う。学習の経路は pickle だけを読む。
"""
from __future__ import annotations

import json
import os
import time

from . import data as DATA
from . import perturb as P
from . import seal as S
from .config import CONDITIONS, PREREG, DataSpec, RunConfig, data_paths
from .train_run import run_one


def _cfg(cond, g, t, calib: dict, work_dir, seal_dir, prefix_dir, data=DataSpec(), perturb=None, **kw) -> RunConfig:
    return RunConfig(cond=cond, gen_seed=g, train_seed=t, stage3_updates=calib["U"], stage3_lr=calib["lr"][cond], device=calib["device"],
                     data=data, perturb=perturb, work_dir=work_dir, seal_dir=seal_dir,
                     eval_prefix_path=os.path.join(prefix_dir, f"evalset_g{g}.prefix.json"), **kw)


def main_run_configs(calib: dict, work_dir: str, seal_dir: str, prefix_dir: str, data: DataSpec = DataSpec(),
                     gen_seeds=PREREG["gen_seeds"], train_seeds=PREREG["train_seeds"]) -> list[RunConfig]:
    """比較条件 2 × 生成シード 3 × 学習シード 2 = 12 実行。同じ ( 生成シード、学習シード ) の両条件は、段 1 と段 2 を共有する。"""
    return [_cfg(c, g, t, calib, work_dir, seal_dir, prefix_dir, data) for g in gen_seeds for t in train_seeds for c in CONDITIONS]


def k5_configs(calib: dict, work_dir: str, seal_dir: str, prefix_dir: str, data: DataSpec = DataSpec(), perturbs=P.PERTURBATIONS) -> dict:
    """基準: 生成シード 100、学習シード 100 から 105 ( 各比較条件 6 実行。学習シード 100 は校正の実行と共有 )。摂動: 摂動 × 両条件 ( 学習シード 100 )。"""
    g = PREREG["calib_gen_seed"]
    base = [_cfg(c, g, t, calib, work_dir, seal_dir, prefix_dir, data) for t in PREREG["k5_train_seeds"] for c in CONDITIONS]
    pert = [_cfg(c, g, PREREG["calib_train_seed"], calib, work_dir, seal_dir, prefix_dir, data, perturb=p) for p in perturbs for c in CONDITIONS]
    return dict(base=base, perturbed=pert)


def k6_configs(calib: dict, work_dir: str, seal_dir: str, prefix_dir: str, data: DataSpec = DataSpec()) -> list[RunConfig]:
    """用量反応: 生成シード 0、学習シード 0、繰り返しの回数 0 と 1,000 ( 250 は主実行 ) × 両条件。頻度の対照以外の族の文書数は固定。"""
    g, t = PREREG["k6_gen_seed"], PREREG["k6_train_seed"]
    out = []
    for k in (0, 1000):
        spec = DataSpec(**{**data.__dict__, "freq_per_set": k})
        out += [_cfg(c, g, t, calib, work_dir, seal_dir, prefix_dir, spec, tag=f"dose{k}") for c in CONDITIONS]
    return out


def run_sequence(configs: list[RunConfig], resume: bool = True, log=print) -> list[dict]:
    """順に実行する。実行の記録が既にあれば再利用する ( resume )。データは、実行の直前に作る ( 生成器 )。"""
    recs = []
    for cfg in configs:
        out = os.path.join(cfg.work_dir, "runs", cfg.run_id() + ".json")
        if resume and os.path.exists(out):
            recs.append(json.load(open(out))); continue
        DATA.build(cfg.gen_seed, cfg.data, cfg.work_dir)
        t = time.time()
        r = run_one(cfg)
        log(f"{cfg.run_id()}: {r['status']} {time.time() - t:.1f}s")
        recs.append(r)
    return recs


def k6_reference(seal_dir: str, work_dir: str, data: DataSpec = DataSpec(), gen_seeds=PREREG["gen_seeds"]) -> dict:
    """検査 K6 の参照値の起動口。事前登録の版の後半 ( 手順 3 ) で、生成シードごとに表層の線形分類器を学習し、全水準の切替率を記録する。"""
    from ..eval import surface_reference as SR
    out = {}
    for g in gen_seeds:
        DATA.build(g, data, work_dir)
        pk = data_paths(work_dir, g, data)[0]
        out[g] = SR.run_reference(seal_dir, pk, g, out_path=os.path.join(work_dir, "k6", f"reference_g{g}.json"))
    return out


def k6_dose_response(calib: dict, work_dir: str, seal_dir: str, prefix_dir: str, main_records: list[dict], data: DataSpec = DataSpec(), log=print) -> dict:
    """検査 K6 の用量反応の起動口。回数 0 と 1,000 の 4 実行を行い、主実行の ( 生成シード 0、学習シード 0 ) の 2 実行 ( 回数 250 ) と合わせて記録する。"""
    from ..eval import evaluator as EV
    recs = run_sequence(k6_configs(calib, work_dir, seal_dir, prefix_dir, data), log=log)
    main = [r for r in main_records if (r["config"]["gen_seed"], r["config"]["train_seed"]) == (PREREG["k6_gen_seed"], PREREG["k6_train_seed"])]
    return EV.k6_dose_record(seal_dir, recs + main, out_path=os.path.join(work_dir, "k6", "dose_response.json"))
