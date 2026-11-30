from __future__ import annotations

import collections
import random

from ..world import gen as G
from ..world import sampler as SM
from . import learn as LN

BATCH = 16
PAIRS = 8


class StageSampler:
    """段の列 ( 段の分布の名前と更新数の組 ) に従い、更新ごとの標本を ( シード、更新の番号 ) の関数として取り出す。"""

    def __init__(self, seed: int, u_stage: int, mode: str = "normal", schedule: tuple[tuple[str, int], ...] | None = None):
        assert mode in ("normal", "NC1", "NC2")
        self.seed, self.U, self.mode = seed, u_stage, mode
        self.schedule = schedule or tuple((s, u_stage) for s in LN.STAGES)
        self.bounds = [sum(u for _, u in self.schedule[: i + 1]) for i in range(len(self.schedule))]
        self.stage_counts = collections.Counter()
        self.plain_counts: dict[str, collections.Counter] = {t: collections.Counter() for t in LN.TASKS}
        self.stage_log: list[int] = []

    def stage_index(self, step: int) -> int:
        for i, b in enumerate(self.bounds):
            if step < b:
                return i
        return len(self.bounds) - 1

    def batch(self, step: int):
        stage = self.schedule[self.stage_index(step)][0]
        rng = SM.update_rng(self.seed, step, "doc")
        docs = []
        for i in range(BATCH):
            task = LN.TASKS[(step * BATCH + i) % 3]
            g = LN.make_group(rng, task, stage)
            q = LN.pick_question(rng, g)
            marked0 = rng.random() < 0.5
            ans = q.ans_marked if marked0 else q.ans_unmarked
            render_q, render_m = q, marked0
            if self.mode == "NC1":
                render_m = rng.random() < 0.5
            if self.mode == "NC2":
                render_q = LN.pick_question(rng, g)
            it = g.item(render_q, render_m, answer=ans)
            docs.append(G.to_ids(it.doc()))
            self.stage_counts[stage] += 1
            if stage == "plain":
                self.plain_counts[task][g.content] += 1
        self.stage_log.append(self.stage_index(step))
        pairs = []
        if stage != "plain":
            cyc = (list(LN.TASKS) * 4)[step % 3: step % 3 + PAIRS]
            for k, t in enumerate(cyc):
                p = LN.sample_pair(SM.update_rng(self.seed, step, f"pair{k}"), t, stage)
                pairs.append((G.to_ids(p[0]), G.to_ids(p[1])))
        return docs, pairs, self.stage_index(step)
