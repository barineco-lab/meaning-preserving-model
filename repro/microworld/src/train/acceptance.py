"""受理の循環 ( 第 4.3 節 )。20 更新の束ごとに、保存した区別の一覧の各対が絶対の下限を満たすかを検査する。

受理の判定は scorer ( 対の添字の列から ( 区別、交換の一致 ) を返す関数 ) だけに依る。観測の実行 ( enforce = False ) は、判定を計算して記録するだけで、束を棄却しない。
"""
from __future__ import annotations

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Callable

import torch

from . import losses as L
from .stages import StageTrainer

BUNDLE = 20
LIST_MAX = 64
START_AFTER = 8
FLOOR_DIST, FLOOR_AGREE = 0.5, 0.9
ENTRY_DIST, ENTRY_AGREE, ENTRY_STREAK = 0.6, 0.95, 3
EMA_DECAY, SPEED_MARGIN = 0.5, 0.01
STALL_AFTER = 5
MAX_TRIES = 12
WINDOW = 32
DOCS_PER_UPDATE = 16

Scorer = Callable[[list[int]], tuple[torch.Tensor, torch.Tensor]]


@dataclass
class BundleRecord:
    bundle: int
    update_end: int
    listed: int
    active: bool
    decision: str                  # accept / reject
    reason: str
    a_L: float | None
    a_ref: float | None
    min_distinct: float | None
    min_agree: float | None
    enforced: bool


@dataclass
class AcceptState:
    listed: list[int] = field(default_factory=list)            # E_acc の添字
    ema: dict[int, float] = field(default_factory=dict)
    streak: dict[int, int] = field(default_factory=dict)
    tries: dict[int, int] = field(default_factory=dict)
    window: list[int] = field(default_factory=list)
    accepted: int = 0
    rejected: int = 0
    consecutive_reject: int = 0
    dropped_docs: int = 0
    u8: int | None = None
    bundles_total: int = 0
    bundles_active: int = 0
    would_reject: int = 0
    nonfinite: int = 0
    records: list[BundleRecord] = field(default_factory=list)


class AcceptanceCycle:
    def __init__(self, trainer: StageTrainer, acc_pairs, window: int = WINDOW, solver: str = "forward",
                 scorer: Scorer | None = None, enforce: bool = True, seed: int = 0):
        self.t = trainer
        self.pairs = [tuple(p) for p in acc_pairs]
        # 一覧、窓の対は、互いに異なる対 ( 記号の列の組 ) だけ
        seen, uniq = set(), []
        for p in self.pairs:
            if p not in seen:
                seen.add(p); uniq.append(p)
        self.pairs = uniq
        self.win_size = window
        self.solver = solver
        self.enforce = enforce
        self.rng = random.Random(seed)
        self.queue = list(range(len(self.pairs)))
        self.rng.shuffle(self.queue)
        self.scorer = scorer or self._model_scorer
        self.st = AcceptState()
        self.snap = trainer.snapshot()

    def _model_scorer(self, idx: list[int]):
        return L.pair_scores(self.t.model, [self.pairs[i] for i in idx], solver=self.solver)

    def _scores(self, idx: list[int]):
        if not idx:
            return torch.zeros(0), torch.zeros(0)
        return self.scorer(idx)

    def _fill_window(self) -> None:
        while len(self.st.window) < self.win_size and self.queue:
            self.st.window.append(self.queue.pop())

    def check(self) -> tuple[bool, str, dict]:
        """束の境界の検査。受理なら True。"""
        st = self.st
        st.bundles_total += 1
        self._fill_window()
        info = dict(active=False, a_L=None, a_ref=None, min_distinct=None, min_agree=None)
        prev_listed_len = len(st.listed)
        d_w, a_w = self._scores(st.window)
        if st.window and (not torch.isfinite(d_w).all() or not torch.isfinite(a_w).all()):
            st.nonfinite += 1
            return False, "非有限のスコア", info
        for k, i in enumerate(list(st.window)):
            dv = float(d_w[k])
            av = float(a_w[k])
            if not math.isfinite(dv) or not math.isfinite(av):
                st.nonfinite += 1
                return False, "非有限のスコア", info
            ok = bool(dv >= ENTRY_DIST and av >= ENTRY_AGREE)
            st.streak[i] = st.streak.get(i, 0) + 1 if ok else 0
            st.tries[i] = st.tries.get(i, 0) + 1
            if st.streak[i] >= ENTRY_STREAK and len(st.listed) < LIST_MAX:
                st.listed.append(i); st.ema[i] = av; st.window.remove(i)
            elif st.tries[i] >= MAX_TRIES:
                st.window.remove(i)
        if len(st.listed) >= START_AFTER:
            if st.u8 is None:
                st.u8 = self.t.step_i
            st.bundles_active += 1
            d, a = self._scores(st.listed)
            if not torch.isfinite(d).all() or not torch.isfinite(a).all():
                st.nonfinite += 1
                info["active"] = True
                return False, "非有限のスコア", info
            # Measure speed-limit drift on previously listed pairs so newly promoted items
            # (whose initial EMA equals their current score) cannot dilute an existing drop.
            speed_n = prev_listed_len if prev_listed_len >= START_AFTER else len(st.listed)
            aL = float(a[:speed_n].mean())
            aref = sum(st.ema[i] for i in st.listed[:speed_n]) / speed_n
            if not math.isfinite(aL) or not math.isfinite(aref):
                st.nonfinite += 1
                info["active"] = True
                return False, "非有限のスコア", info
            info.update(active=True, a_L=aL, a_ref=aref, min_distinct=float(d.min()), min_agree=float(a.min()))
            if bool((d < FLOOR_DIST).any()) or bool((a < FLOOR_AGREE).any()):
                return False, "絶対の下限", info
            if aL < aref - SPEED_MARGIN:
                return False, "速度の制限", info
            for k, i in enumerate(st.listed):
                st.ema[i] = EMA_DECAY * st.ema[i] + (1 - EMA_DECAY) * float(a[k])
        return True, "受理", info

    def _state_snapshot(self) -> tuple:
        st = self.st
        return (
            list(st.listed),
            dict(st.ema),
            dict(st.streak),
            dict(st.tries),
            list(st.window),
            list(self.queue),
            st.u8,
        )

    def _restore_state_snapshot(self, state_snap: tuple) -> None:
        st = self.st
        listed, ema, streak, tries, window, queue, u8 = state_snap
        st.listed = list(listed)
        st.ema = dict(ema)
        st.streak = dict(streak)
        st.tries = dict(tries)
        st.window = list(window)
        self.queue = list(queue)
        st.u8 = u8

    def run_bundle(self, pre_hook: Callable[[], None] | None = None, post_hook: Callable[[], None] | None = None) -> str:
        """pre_hook は、束の更新の前に呼ぶ ( 陽性対照 P5、P6 の注入 )。post_hook は、更新の後、検査の前に呼ぶ。"""
        st = self.st
        state_snap = self._state_snapshot()
        if pre_hook is not None:
            pre_hook()
        bundle_nonfinite = False
        for _ in range(BUNDLE):
            gn = self.t.update(self.t.loss())
            if not (isinstance(gn, (int, float)) and math.isfinite(gn)):
                st.nonfinite += 1
                bundle_nonfinite = True
        if post_hook is not None:
            post_hook()
        if not all(torch.isfinite(p).all() for p in self.t.model.parameters()):
            st.nonfinite += 1
            bundle_nonfinite = True
        if bundle_nonfinite:
            st.bundles_total += 1
            active = len(st.listed) >= START_AFTER
            if active:
                st.bundles_active += 1
            ok, why, info = False, "非有限の更新", dict(active=active, a_L=None, a_ref=None, min_distinct=None, min_agree=None)
        else:
            ok, why, info = self.check()
        rec = BundleRecord(st.bundles_total, self.t.step_i, len(st.listed), info.get("active", False), "accept" if ok else "reject", why,
                           info.get("a_L"), info.get("a_ref"), info.get("min_distinct"), info.get("min_agree"), self.enforce)
        st.records.append(rec)
        if not ok:
            st.would_reject += 1
        if ok or not self.enforce:
            self.snap = self.t.snapshot()
            st.accepted += 1
            st.consecutive_reject = 0
            return "accept" if ok else "observed_reject"
        self.t.restore(self.snap)
        self._restore_state_snapshot(state_snap)
        st.rejected += 1
        st.consecutive_reject += 1
        st.dropped_docs += BUNDLE * DOCS_PER_UPDATE
        if st.consecutive_reject >= STALL_AFTER:
            return "stall"
        return "reject"

    def summary(self) -> dict:
        st = self.st
        total = max(1, st.bundles_total)
        return dict(bundles_total=st.bundles_total, accepted=st.accepted, rejected=st.rejected, would_reject=st.would_reject,
                    acceptance_rate=st.accepted / total, dropped_docs=st.dropped_docs, u8=st.u8,
                    r=st.bundles_active / total, active_bundles=st.bundles_active, listed=len(st.listed),
                    enforce=self.enforce, distinct_pairs=len(self.pairs), nonfinite_updates=st.nonfinite,
                    false_reject_rate=(st.would_reject / max(1, st.bundles_active)) if not self.enforce else None)
