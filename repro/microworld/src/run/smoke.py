from __future__ import annotations

import json
import os
import shutil
import sys

from . import seal as S
from .config import DataSpec, RunConfig
from .train_run import run_one

SMOKE_DATA = DataSpec(n1=300, n2=600, n3=7500, n_acc=64, n_val=200)


def prepare(work: str, gen_seed: int = 100) -> str:
    from ..eval import prepare as PREP
    if os.path.exists(work) and not os.path.exists(os.path.join(work, "seal", "seal.json")):
        shutil.rmtree(work)
    if os.path.exists(os.path.join(work, "seal", "seal.json")):
        return os.path.join(work, "seal")
    return PREP.prepare(work, [gen_seed], SMOKE_DATA, scale=0.05)["seal_dir"]


def smoke(device: str, work: str, gen_seed: int = 100) -> dict:
    seal_dir = prepare(work, gen_seed)
    out = {}
    for cond in ("seed", "plain"):
        cfg = RunConfig(cond=cond, gen_seed=gen_seed, train_seed=100, stage3_updates=20, stage3_lr=1e-3, device=device, data=SMOKE_DATA,
                        stage1_updates=20, stage1_lr=2e-3, stage2_updates=20, stage2_lr=2e-3, work_dir=work, seal_dir=seal_dir,
                        eval_prefix_path=os.path.join(work, "eval", f"evalset_g{gen_seed}.prefix.json"), tag="smoke", reserve_seconds=5)
        r = run_one(cfg)
        out[cond] = dict(status=r["status"], resources=r["resources"], k1_pass=r["k1"]["pass"], k4=r["k4"]["pass_"], k3_floor_ok=r["k3"]["floor_ok"],
                         outputs_finite=r.get("outputs_finite"), val3_L_text=r["val3_L_text"], hash_match=r["stage3_start_hash_matches_stage2_end"],
                         acceptance=r["stage3"]["acceptance"], code_head=r["environment"]["code_head"]["kind"], params=r["params"]["合計"],
                         seal=r["seal"]["manifest_sha256"][:12], stage12_times=r["stage12"]["times"])
    return out


if __name__ == "__main__":
    dev = sys.argv[1]
    work = sys.argv[2]
    print(json.dumps(smoke(dev, work), ensure_ascii=False, indent=1, default=float))
