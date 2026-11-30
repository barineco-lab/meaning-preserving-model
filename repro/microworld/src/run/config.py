"""実行の設定。事前登録の固定値は PREREG に集める。校正が決める値 ( 段 3 の更新数 U、学習率、デバイス ) は呼び出し側が与える。"""
from __future__ import annotations

import dataclasses
import json
from dataclasses import dataclass, field

PREREG = dict(
    gate="C0",                 # 手続き ( i ) の採用
    stage1_updates=2400, stage1_lr=2e-3,       # 手続き ( v ) の S2
    stage2_updates=1500, stage2_lr=2e-3,
    gen_seeds=(0, 1, 2), train_seeds=(0, 1), calib_gen_seed=100, calib_train_seed=100,
    k5_train_seeds=(100, 101, 102, 103, 104, 105),
    k6_gen_seed=0, k6_train_seed=0, k6_repeat_counts=(0, 250, 1000),
    max_seconds=1800.0, max_rss_gib=8.0, stage12_max_seconds=450.0,
    u_cap=3900, u_budget_seconds=900.0, u_min=1300,
)
CONDITIONS = ("seed", "plain")
CONDITION_LABEL = {"seed": "種あり", "plain": "種なし"}


@dataclass(frozen=True)
class DataSpec:
    n1: int = 3000
    n2: int = 12000
    n3: int = 60000
    n_acc: int = 512
    freq_per_set: int | None = None        # None: 主実行の値 ( n3 = 60,000 で 250 )
    n_val: int = 2000

    def tag(self) -> str:
        return f"n{self.n1}-{self.n2}-{self.n3}-{self.n_acc}-f{self.freq_per_set}"


@dataclass
class RunConfig:
    cond: str
    gen_seed: int
    train_seed: int
    stage3_updates: int
    stage3_lr: float
    device: str = "cpu"
    data: DataSpec = field(default_factory=DataSpec)
    stage1_updates: int = PREREG["stage1_updates"]
    stage1_lr: float = PREREG["stage1_lr"]
    stage2_updates: int = PREREG["stage2_updates"]
    stage2_lr: float = PREREG["stage2_lr"]
    gate: str = PREREG["gate"]
    perturb: str | None = None             # K5: a_half, b_double, c_contribution
    observe_only: bool = False             # K3 の観測の実行: 受理の判定を計算だけ行う
    enforce_acceptance: bool = True        # 陽性対照 P5 の「受理の循環を外した実行」では False
    max_seconds: float = PREREG["max_seconds"]
    max_rss_gib: float = PREREG["max_rss_gib"]
    reserve_seconds: float = 60.0          # 段 3 の後の評価と検査のために残す時間
    recheck_every: int = 10                # K3: 独立の実装で再計算する受理した束の間隔
    work_dir: str = "work"
    seal_dir: str | None = None
    eval_prefix_path: str | None = None
    tag: str = ""

    def run_id(self) -> str:
        p = f"_{self.perturb}" if self.perturb else ""
        o = "_obs" if self.observe_only else ""
        t = f"_{self.tag}" if self.tag else ""
        return f"{self.cond}_g{self.gen_seed}_t{self.train_seed}_{self.device}{p}{o}{t}"

    def to_json(self) -> dict:
        return json.loads(json.dumps(dataclasses.asdict(self), default=str))


def data_paths(work_dir: str, gen_seed: int, spec: DataSpec) -> tuple[str, str]:
    import os
    d = os.path.join(work_dir, "data")
    os.makedirs(d, exist_ok=True)
    tag = f"g{gen_seed}_{spec.tag()}"
    return os.path.join(d, f"learner_{tag}.pkl"), os.path.join(d, f"calib_reference_{tag}.json")
