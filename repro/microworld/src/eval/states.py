"""判定の規則の機械的な実装。入力は集計した値だけで、学習も正解も読まない。"""
from __future__ import annotations

from math import comb

N_RUNS = 6
PASS_MIN, FAIL_MAX = 5, 2

STATE_NEED = "種が要ることが示された"
STATE_NOT_NEEDED = "種なしでも成立した"
STATE_HARMFUL = "種が有害"
STATE_BOTH_FAIL = "両方不成立"
STATE_SEED_UNLEARNED = "種ありの学習不成立"
STATE_UNMEASURED = "未測定"
SIX_STATES = (STATE_NEED, STATE_NOT_NEEDED, STATE_HARMFUL, STATE_BOTH_FAIL, STATE_SEED_UNLEARNED, STATE_UNMEASURED)

COND_OK, COND_FAIL, COND_SEED_DEP, COND_UNMEASURED = "成立", "不成立", "シード依存", "未測定"

THRESHOLDS = dict(
    switch={"L1": 0.90, "L2": 0.85, "L3": 0.80},
    smuggle={"L1U": 0.05, "F": 0.05, "L2U": 0.10, "L3U": 0.10},
    pos=0.95, extra=0.90, min_pairs=150,
)

REASONS = dict(
    seed_dep="シード依存", validity="妥当性の検査の失敗", incomplete="未完了が多い", init_dep="初期値の依存",
    accept_blocked="受理の循環の阻害", accept_asym="受理の循環の非対称", calib_fail="校正の通過条件の不成立",
    proto_fail="試作の基準の不成立", not_evaluable="評価不能",
)


def binom_pass_probs(p: float, n: int = N_RUNS) -> dict:
    """各実行の通過確率 p のときの、6 実行の通過数の分布から得る状態の確率。"""
    pmf = [comb(n, k) * p ** k * (1 - p) ** (n - k) for k in range(n + 1)]
    return dict(ok=sum(pmf[PASS_MIN:]), seed_dep=sum(pmf[FAIL_MAX + 1: PASS_MIN]), fail=sum(pmf[: FAIL_MAX + 1]), pmf=pmf)


def cond_state(passes: int, incomplete: int) -> tuple[str, str | None]:
    """比較条件の課題ごとの状態。未完了が 2 以上なら未測定 ( 通過数の分母は 6 のまま )。"""
    if incomplete >= 2:
        return COND_UNMEASURED, REASONS["incomplete"]
    if passes >= PASS_MIN:
        return COND_OK, None
    if passes <= FAIL_MAX:
        return COND_FAIL, None
    return COND_SEED_DEP, REASONS["seed_dep"]


def acceptance_flags(r_values: dict[str, list[float]], threshold: float = 0.5) -> dict:
    """比較条件ごとに、r < 0.5 の未稼働の実行が 6 実行のうち 3 以上なら、比較条件が未稼働。"""
    idle = {c: sum(1 for r in rs if r is None or r < threshold) for c, rs in r_values.items()}
    idle_cond = {c: n >= 3 for c, n in idle.items()}
    both = all(idle_cond.values()) and len(idle_cond) == 2
    one = sum(idle_cond.values()) == 1
    return dict(idle_runs=idle, idle_condition=idle_cond, asymmetric=bool(one), both_idle=bool(both))


def six_state(seed: tuple[str, str | None], plain: tuple[str, str | None], *, calibration: dict | None = None, asymmetric: bool = False,
              evaluable: bool = True, k5_mismatch: bool = False) -> tuple[str, str | None]:
    """課題ごとの六状態。calibration: dict(seed_unlearned=bool, failure=理由 or None)。"""
    cal = calibration or {}
    if cal.get("seed_unlearned"):
        return STATE_SEED_UNLEARNED, "校正の学習の成立の条件が種ありで不成立"
    if cal.get("failure"):
        return STATE_UNMEASURED, f"{REASONS['calib_fail']}: {cal['failure']}"
    if not evaluable:
        return STATE_UNMEASURED, REASONS["not_evaluable"]
    if asymmetric:
        return STATE_UNMEASURED, REASONS["accept_asym"]
    if k5_mismatch:
        return STATE_UNMEASURED, REASONS["init_dep"]
    s, p = seed[0], plain[0]
    for st, why in (seed, plain):
        if st == COND_UNMEASURED:
            return STATE_UNMEASURED, why
    if COND_SEED_DEP in (s, p):
        return STATE_UNMEASURED, REASONS["seed_dep"]
    if s == COND_OK and p == COND_FAIL:
        return STATE_NEED, None
    if s == COND_OK and p == COND_OK:
        return STATE_NOT_NEEDED, None
    if s == COND_FAIL and p == COND_OK:
        return STATE_HARMFUL, None
    return STATE_BOTH_FAIL, None


def false_positive_reference(p_seed: float, p_plain: float) -> dict:
    """「種が要る」と「種が有害」の偽陽性の目安 ( 成立の確率と不成立の確率の積。独立を仮定 )。"""
    a, b = binom_pass_probs(p_seed), binom_pass_probs(p_plain)
    return dict(need=a["ok"] * b["fail"], harmful=a["fail"] * b["ok"])
