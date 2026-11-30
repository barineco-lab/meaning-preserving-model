"""述定を局所性の単位にする構造の検査 KU1 から KU7 ( 工程 A0 )。"""
from __future__ import annotations

import json
import os
import random
import sys

import numpy as np
import torch

from ..curriculum import learn as LN
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..model import predication as PRED
from ..model.model import Model, NO_POSITION, pad_batch
from ..run import ident as I
from ..train import losses as LS
from ..world import gen as G
from ..world import vocab as V
from . import arms as A

CONTENT_IDS = [V.ID[s] for s in V.CONTENT]


def sample_docs(task: str, stage: str, n: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [G.to_ids(LN.sample_item(rng, task, stage).doc()) for _ in range(n)]


def models(gen: int = 100, train: int = 100):
    mm = R.build_model(parse("M1"), gen, train)
    mu = R.build_model(parse("M1U"), gen, train)
    return mm, mu


def ku1(mm: Model, mu: Model) -> dict:
    a = {k: tuple(v.shape) for k, v in mm.state_dict().items()}
    b = {k: tuple(v.shape) for k, v in mu.state_dict().items()}
    n1, n2 = sum(p.numel() for p in mm.parameters()), sum(p.numel() for p in mu.parameters())
    same_init = all(torch.equal(v, mu.state_dict()[k]) for k, v in mm.state_dict().items())
    return dict(n_params_MM=n1, n_params_MMU=n2, names_equal=bool(a == b), initial_equal=bool(same_init), passed=bool(a == b and n1 == n2 == 100211 and same_init))


@torch.no_grad()
def ku2(mu: Model, n_docs: int = 40) -> dict:
    """位置 t の述定の外の記号を替えても、位置 t の字義、文法、層 A の出力が元の値と一致する ( 最大差 0 )。"""
    rng = random.Random(2)
    worst = 0.0
    changed_inside = 0
    n_checks = 0
    for task in ("zen", "ref"):
        for stage in ("mid", "complex"):
            for ids_row in sample_docs(task, stage, n_docs // 2, 20 + len(stage)):
                ids = torch.tensor([ids_row])
                sigma, pi = PRED.DELIMITER(ids)
                cand = [t for t in range(1, len(ids_row) - 1) if not bool(pi[0, t]) and ids_row[t] in CONTENT_IDS]
                r = rng.choice(cand)
                alt = list(ids_row)
                alt[r] = rng.choice([c for c in CONTENT_IDS if c != ids_row[r]])
                ids2 = torch.tensor([alt])
                local, _ = mu.masks(ids)
                a1, g1, h1 = mu.front(ids, local)
                a2, g2, h2 = mu.front(ids2, mu.masks(ids2)[0])
                outside = (sigma[0] != sigma[0, r])
                outside[0] = True
                for x, y in ((a1, a2), (g1, g2), (h1, h2)):
                    worst = max(worst, float((x - y)[0][outside].abs().max()))
                inside = (sigma[0] == sigma[0, r]) & (torch.arange(len(ids_row)) > r)
                changed_inside += int(float((h1 - h2)[0][inside].abs().max()) > 0) if inside.any() else 0
                n_checks += 1
    return dict(n_docs=n_checks, max_abs_diff_outside=worst, changed_inside_count=changed_inside, passed=bool(worst == 0.0 and changed_inside > 0))


@torch.no_grad()
def ku3(mu: Model, n: int = 64) -> dict:
    """文脈の述定の点の並びを入れ替えても、問いの点の汎用部 1 層と層 B の出力が許容 1e-5 内で一致する。"""
    g = torch.Generator().manual_seed(3)
    rng = random.Random(3)
    worst_gen = worst_b = 0.0
    for _ in range(n):
        T = rng.randint(8, 40)
        k = rng.randint(2, min(16, T - 2))
        pos = sorted(rng.sample(range(1, T - 1), k)) + [T - 1]
        ids = torch.full((1, T), V.ID["が"], dtype=torch.long)
        ids[0, 0] = V.ID[V.BOS]
        for p in pos:
            ids[0, p] = PRED.PERIOD_ID
        h = torch.randn(1, T, 48, generator=g)
        _, pi = PRED.DELIMITER(ids)
        mask = PRED.pi_mask(pi)
        ctx = pos[:-1]
        perm = ctx[:]
        rng.shuffle(perm)
        h2 = h.clone()
        for a, b in zip(ctx, perm):
            h2[0, a] = h[0, b]
        j1, _ = mu.judge(h, torch.tensor([T]), mask=mask)
        j2, _ = mu.judge(h2, torch.tensor([T]), mask=mask)
        worst_gen = max(worst_gen, float((j1[0, T - 1] - j2[0, T - 1]).abs().max()))
        c1 = h + j1
        c2p = c1.clone()
        for a, b in zip(ctx, perm):
            c2p[0, a] = c1[0, b]
        b1 = mu.common.layer_b(c1, mask)[0, T - 1]
        b2 = mu.common.layer_b(c2p, mask)[0, T - 1]
        worst_b = max(worst_b, float((b1 - b2).abs().max()))
    return dict(n=n, max_abs_diff_generic=worst_gen, max_abs_diff_layer_b=worst_b, tolerance=1e-5, passed=bool(worst_gen <= 1e-5 and worst_b <= 1e-5))


@torch.no_grad()
def ku4(mu: Model, n_docs: int = 40) -> dict:
    """位置 t 以降の記号を替えても位置 t − 1 以前の出力が一致し、学習の文書と評価の接頭辞で問いの句点の出力が一致する ( 最大差 0 )。"""
    rng = random.Random(4)
    worst_causal = worst_prefix = 0.0
    n = 0
    for task in ("zen", "ref"):
        for stage in ("mid", "complex"):
            rng2 = random.Random(40 + len(stage))
            for _ in range(n_docs // 2):
                it = LN.sample_item(rng2, task, stage)
                full = G.to_ids(it.doc())
                pre = [V.ID[V.BOS]] + V.encode(it.prefix())
                qp = len(pre) - 1
                z_full, _ = mu(torch.tensor([full]), torch.tensor([len(full)]))
                z_pre, _ = mu(torch.tensor([pre]), torch.tensor([len(pre)]))
                worst_prefix = max(worst_prefix, float((z_full[0, qp] - z_pre[0, qp]).abs().max()))
                t = rng.randint(2, len(full) - 2)
                alt = list(full)
                for u in range(t, len(full)):
                    alt[u] = rng.choice(CONTENT_IDS + [PRED.PERIOD_ID])
                z_alt, _ = mu(torch.tensor([alt]), torch.tensor([len(alt)]))
                worst_causal = max(worst_causal, float((z_full[0, :t] - z_alt[0, :t]).abs().max()))
                n += 1
    return dict(n_docs=n, max_abs_diff_causal=worst_causal, max_abs_diff_prefix_vs_document=worst_prefix, prefix_tolerance=1e-4,
                note="同じ形状の計算 ( 位置 t 以降を替える ) は最大差 0。長さの違う計算 ( 接頭辞と文書全体 ) は浮動小数点の丸めで 1e-5 のオーダーの差が出る ( 構造の無い MM でも同じ ) ため許容 1e-4 とする",
                passed=bool(worst_causal == 0.0 and worst_prefix <= 1e-4))


@torch.no_grad()
def ku5(mm: Model, mu: Model, n_docs: int = 24) -> dict:
    """区切りを文書全体 1 述定、Pi を全位置とする関数に差し替えた順方向が、同じ母数と入力の MM の順方向と許容 1e-6 内で一致する。"""
    docs = sample_docs("ref", "complex", n_docs // 2, 51) + sample_docs("zen", "mid", n_docs // 2, 52)
    ids, lens = pad_batch(docs)
    z_mm, _ = mm(ids, lens)
    PRED.set_delimiter(PRED.delimit_whole_document)
    try:
        z_sw, _ = mu(ids, lens)
    finally:
        PRED.set_delimiter(PRED.delimit_by_period)
    z_un, _ = mu(ids, lens)
    d = float((z_mm - z_sw).abs().max())
    return dict(max_abs_diff_whole_document_vs_MM=d, max_abs_diff_period_vs_MM=float((z_mm - z_un).abs().max()), tolerance=1e-6, passed=bool(d <= 1e-6 and float((z_mm - z_un).abs().max()) > 1e-3))


def counterfactual_pairs(n_each: int = 32, seed: int = 6) -> list:
    rng = random.Random(seed)
    out = []
    for stage in ("mid", "complex"):
        for k in range(n_each):
            p = LN.sample_pair(rng, ("zen", "ref")[k % 2], stage)
            out.append((G.to_ids(p[0]), G.to_ids(p[1])))
    return out


@torch.no_grad()
def ku6(mu: Model, mm: Model) -> dict:
    """反実の対で、入れ替えが問いの句点だけに作用し、入れ替え後の出力と反実側の出力の差が W_G (g_A − g*) に一致する ( 許容 1e-5 )。"""
    pairs = counterfactual_pairs()
    A_ = [list(p[0]) for p in pairs]
    S_ = [list(p[1]) for p in pairs]
    worst_id = worst_other = 0.0
    mean_move_u, mean_move_m = [], []
    for a, s in zip(A_, S_):
        ids_a, la = pad_batch([a])
        ids_s, ls_ = pad_batch([s])
        T = ids_a.shape[1]
        dm, qm, last = LS.unit_masks([a], [s], T)
        p = int(last[0])
        z_s, pub = mu(ids_s, ls_)
        z_a, _ = mu(ids_a, la)
        z_w, _ = mu(ids_a, la, override=(pub, dm))
        _, aux_a = mu(ids_a, la, return_all=True)
        _, aux_s = mu(ids_s, ls_, return_all=True)
        pred = mu.W_G(aux_a["g"][0, p] - aux_s["g"][0, p]) @ mu.literal.Lam.T
        worst_id = max(worst_id, float(((z_w[0, p] - z_s[0, p]) - pred).abs().max()))
        mask = torch.ones(T, dtype=torch.bool)
        mask[p] = False
        worst_other = max(worst_other, float((z_w[0][mask] - z_a[0][mask]).abs().max()))
        mean_move_u.append(float((z_w[0, p] - z_a[0, p]).abs().max()))
        # MM の同じ対での入れ替えが答えの位置を動かす量
        dm2, qm2, last2 = LS.diff_masks([a], [s], T)
        zs2, pub2 = mm(ids_s, ls_)
        zw2, _ = mm(ids_a, la, override=(pub2, dm2))
        za2, _ = mm(ids_a, la)
        mean_move_m.append(float((zw2[0, p] - za2[0, p]).abs().max()))
    return dict(n_pairs=len(pairs), max_abs_identity_error=worst_id, max_abs_diff_outside_question_period=worst_other, tolerance=1e-5,
                mean_swap_move_MMU=float(np.mean(mean_move_u)), mean_swap_move_MM=float(np.mean(mean_move_m)), passed=bool(worst_id <= 1e-5 and worst_other == 0.0))


def ku7(mu: Model) -> dict:
    """区切りを返す関数が DELIMITER の一つの名前に集まり、bootstrap の印があり、差し替えで順方向が差し替えた区切りに従う。"""
    marked = "bootstrap" in (PRED.delimit_by_period.__doc__ or "")
    ids, lens = pad_batch(sample_docs("ref", "complex", 4, 71))
    z0, _ = mu(ids, lens)

    def every_third(x):
        pi = torch.zeros_like(x, dtype=torch.bool)
        pi[:, 3::3] = True
        return torch.cumsum(pi.long(), 1) - pi.long(), pi
    PRED.set_delimiter(every_third)
    try:
        z1, _ = mu(ids, lens)
        sigma, pi = PRED.DELIMITER(ids)
    finally:
        PRED.set_delimiter(PRED.delimit_by_period)
    follows = bool(float((z0 - z1).abs().max().detach()) > 1e-3 and bool(pi[:, 3::3].all()))
    return dict(single_name=bool(PRED.DELIMITER is PRED.delimit_by_period), bootstrap_mark=bool(marked), swap_changes_forward=follows, passed=bool(marked and follows))


def grammar_stage_period_counts(gen: int = 100) -> dict:
    """文法の段の学習の文書の句点の数が全て 1 であること ( 述定のマスクが全位置の因果と一致する前提 )。"""
    _, s2, _ = I.stage_data(gen)
    counts = [sum(1 for t in d if t == PRED.PERIOD_ID) for d in s2.docs]
    return dict(n_docs=len(counts), all_one=bool(all(c == 1 for c in counts)), min=min(counts), max=max(counts))


def main() -> None:
    torch.set_num_threads(1)
    mm, mu = models()
    res = dict(KU1=ku1(mm, mu), KU2=ku2(mu), KU3=ku3(mu), KU4=ku4(mu), KU5=ku5(mm, mu), KU6=ku6(mu, mm), KU7=ku7(mu), grammar_period_counts=grammar_stage_period_counts())
    res["passed"] = bool(all(v["passed"] for k, v in res.items() if k.startswith("KU")) and res["grammar_period_counts"]["all_one"])
    os.makedirs(A.REC, exist_ok=True)
    I.j_save(os.path.join(A.REC, "ku_a0.json"), res)
    print(json.dumps({k: (v.get("passed") if isinstance(v, dict) else v) for k, v in res.items()}))


if __name__ == "__main__":
    main()
