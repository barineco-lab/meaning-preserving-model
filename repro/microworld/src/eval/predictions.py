"""実行前の予測 ( 事前登録の基準 ) の構造化と封印。課題ごとに種ありが成立、種なしが不成立。"""
from __future__ import annotations

import os

from ..run import seal as S
from ..run.resources import ROOT, code_head

SPEC_REF = "evaluation-prediction-criteria"

DRAFT = {
    "zen": dict(
        seed="標識がある時だけ、域の中の他の人物を否と導く。標識が無い時、頻度の対照の組でも未充足を保つ",
        plain="頻度の対照の組で否を出す。または標識に応じた切り替えを作らない。または、構文の変異で切り替えが崩れる"),
    "excl": dict(
        seed="枠の下で反対側の正の事実を導き、枠が無い時は未充足を保つ",
        plain="枠の有無に依らない答えを出す。または、構文の変異で崩れる"),
    "ref": dict(
        seed="「その」が同じ一点を指し、標識が無い繰り返しは候補の並立を答える",
        plain="同語の出来事を併合して はい か いいえ を出す。または常に別の点として扱う。または参照を作らない"),
}


def draft_predictions() -> dict:
    """比較条件ごと、課題ごとの予測の状態 ( 種あり: 成立、種なし: 不成立 ) と判定基準。"""
    return dict(spec=SPEC_REF, status="事前登録の基準",
                tasks={t: dict(seed=dict(predicted_state="成立", text=v["seed"]), plain=dict(predicted_state="不成立", text=v["plain"]),
                               predicted_six_state="種が要ることが示された") for t, v in DRAFT.items()})


def eval_source_files() -> dict[str, str]:
    """評価器と判定のコードを封印に束ねる ( 解析のスクリプトは主実行の前に固定する )。"""
    names = ["eval/evaluator.py", "eval/metrics.py", "eval/states.py", "eval/answer_key.py", "eval/surface_reference.py", "run/seal.py", "run/train_run.py",
             "train/acceptance.py"]
    return {f"code:{n}": os.path.join(ROOT, "src", n) for n in names}


def seal_predictions(seal_dir: str, predictions: dict, eval_files: dict[int, tuple[str, str]]) -> dict:
    """eval_files: 生成シード → ( 問いの列のファイル、正解のファイル )。"""
    bound = dict(eval_source_files())
    for g, (pre, key) in eval_files.items():
        bound[f"prefix_g{g}"] = pre
        bound[f"key_g{g}"] = key
    return S.seal(predictions, seal_dir, bound, meta=dict(code_head=code_head(), spec=SPEC_REF))
