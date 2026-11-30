from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

ANS = ["はい", "いいえ", "わかりません", "どちらとも読めます"]
Z = 1.645
FLOOR = 0.5
T_MIN = 3
EPS = 0.05
N_TRIALS = 500
T_SEED = 300
TRAIN_N = 1000


def wbin(p: float, n: int) -> float:
    return Z * math.sqrt(max(p * (1 - p), 0.0) / max(n, 1))


@dataclass
class Part:
    """評価の部分。問い ( 標識あり、なし ) の答え y ( 意味の読み手 )、標識、重み、組の番号、度数表の属性を持つ。"""
    name: str
    y: np.ndarray
    marked: np.ndarray
    w: np.ndarray
    gid: np.ndarray
    role: np.ndarray
    nev: np.ndarray
    index: np.ndarray

    @property
    def q(self) -> int:
        return int(len(self.y))

    @property
    def G(self) -> int:
        return int(len(np.unique(self.gid)))

    def kappa0(self) -> float:
        return float(np.bincount(self.y, minlength=4).max() / len(self.y))


@dataclass
class Cls:
    answer: np.ndarray
    members: list = field(default_factory=list)
    merged: list = field(default_factory=list)
    has_R: bool = False


def vec_digest(v: np.ndarray) -> str:
    return hashlib.sha256(v.astype(np.int8).tobytes()).hexdigest()


def pair_diff(part: Part, a: np.ndarray, b: np.ndarray) -> int:
    d = a != b
    if not d.any():
        return 0
    return int(len(np.unique(part.gid[d])))


class ClassList(list):
    """類の一覧。答えの行列と組ごとの集計の区切りを一度だけ作る。"""

    def tables(self, part: "Part"):
        if getattr(self, "_amat", None) is None:
            self._amat = np.stack([c.answer for c in self]).astype(np.int8)
            self._order = np.argsort(part.gid, kind="stable")
            g = part.gid[self._order]
            self._starts = np.r_[0, np.where(np.diff(g) != 0)[0] + 1]
        return self._amat, self._order, self._starts


@dataclass
class Prepared:
    base: list
    diffs: dict
    r_vec: np.ndarray


def prepare(part: Part, cands: dict[str, np.ndarray], r_vec: np.ndarray) -> Prepared:
    groups: dict[str, list] = {}
    for name, v in cands.items():
        groups.setdefault(vec_digest(v), []).append(name)
    base = []
    for dg, names in groups.items():
        v = cands[names[0]]
        base.append(Cls(v.copy(), list(names), [], bool(np.array_equal(v, r_vec))))
    n = len(base)
    diffs = {}
    order = np.argsort(part.gid, kind="stable")
    g_sorted = part.gid[order]
    starts = np.r_[0, np.where(np.diff(g_sorted) != 0)[0] + 1]
    A = np.stack([c.answer[order] for c in base]) if n else np.zeros((0, part.q), int)
    for i in range(n - 1):
        D = A[i][None, :] != A[i + 1:]
        cnt = np.logical_or.reduceat(D, starts, axis=1).sum(1)
        for k, c in enumerate(cnt):
            diffs[(i, i + 1 + k)] = int(c)
    return Prepared(base, diffs, r_vec)


def merge(prep: Prepared, t: int) -> list[Cls]:
    """違いの組の数が t 未満の類を連鎖で併合する。併合した類の答えは R の類、他は候補の数が最大の類の答え。"""
    base, diffs = prep.base, prep.diffs
    n = len(base)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j), d in diffs.items():
        if d < t:
            parent[find(i)] = find(j)
    comp: dict[int, list[int]] = {}
    for i in range(n):
        comp.setdefault(find(i), []).append(i)
    out = []
    for idxs in comp.values():
        if len(idxs) == 1:
            out.append(base[idxs[0]])
            continue
        members = [m for i in idxs for m in base[i].members]
        has_r = any(base[i].has_R for i in idxs)
        if has_r:
            rep = next(i for i in idxs if base[i].has_R)
        else:
            rep = sorted(idxs, key=lambda i: (-len(base[i].members), vec_digest(base[i].answer)))[0]
        merged = [dict(from_members=base[i].members[:6], n_members=len(base[i].members), diff_groups_to_representative=diffs.get((min(i, rep), max(i, rep)), 0)) for i in idxs if i != rep]
        out.append(Cls(base[rep].answer.copy(), members, merged, has_r))
    out.sort(key=lambda c: (not c.has_R, vec_digest(c.answer)))
    return ClassList(out)


def make_classes(part: Part, cands: dict[str, np.ndarray], r_vec: np.ndarray, t: int) -> list[Cls]:
    return merge(prepare(part, cands, r_vec), t)


def normalise(lp: np.ndarray) -> np.ndarray:
    p = np.exp(lp)
    return p / p.sum(1, keepdims=True)


def hit_rate(part: Part, ans: np.ndarray, pred: np.ndarray) -> float:
    return float((part.w * (pred == ans)).sum() / part.w.sum())


def votes(part: Part, pred: np.ndarray, b: np.ndarray, c: np.ndarray) -> tuple[int, int]:
    diff = b != c
    if not diff.any():
        return 0, 0
    gb = np.bincount(part.gid[diff], weights=(pred[diff] == b[diff]) & (pred[diff] != c[diff]))
    gc = np.bincount(part.gid[diff], weights=(pred[diff] == c[diff]) & (pred[diff] != b[diff]))
    n = max(len(gb), len(gc))
    gb, gc = np.pad(gb, (0, n - len(gb))), np.pad(gc, (0, n - len(gc)))
    return int((gb > gc).sum()), int((gc > gb).sum())


def judge(part: Part, classes: list[Cls], p: np.ndarray, train_acc: float | None) -> dict:
    """学習器の分布 p ( 四つの答えの正規化した確率 ) と評価の部分から照合結果を返す。"""
    pred = p.argmax(1)
    kappa = float(p.max(1).mean())
    k0 = part.kappa0()
    w0 = wbin(k0, part.G)
    low = bool(kappa <= k0 + w0)
    if not isinstance(classes, ClassList):
        classes = ClassList(classes)
    amat, order, starts = classes.tables(part)
    hits = amat == pred[None, :].astype(np.int8)
    m = (hits * part.w[None, :]).sum(1) / part.w.sum()
    soft = [float(p[np.arange(len(pred)), c.answer].mean()) for c in classes]
    b = int(m.argmax())
    best = [i for i in range(len(classes)) if m[i] >= m[b] - 1e-12]
    K = set()
    for bi in best:
        K.add(bi)
        diff = amat != amat[bi][None, :]
        gb = np.add.reduceat((diff & (pred == amat[bi])[None, :])[:, order], starts, axis=1)
        gc = np.add.reduceat((diff & hits)[:, order], starts, axis=1)
        xs, ys = (gb > gc).sum(1), (gc > gb).sum(1)
        for i in range(len(classes)):
            if i in K:
                continue
            x, y = int(xs[i]), int(ys[i])
            if x - y <= Z * math.sqrt(x + y):
                K.add(i)
    floor_ok = bool(m[b] >= FLOOR)
    r_idx = [i for i, c in enumerate(classes) if c.has_R]
    r_in = bool(r_idx and r_idx[0] in K)
    if low and floor_ok:
        result = "低確信"
    elif not floor_ok:
        result = "説明の外"
    elif not r_in:
        result = "浅い候補"
    elif len(K) == 1:
        result = "R 一致"
    else:
        result = "併存"
    gap = None
    if train_acc is not None:
        a = float(train_acc)
        mb = float(m[b])
        width = Z * math.sqrt(a * (1 - a) / TRAIN_N + mb * (1 - mb) / part.G)
        gap = dict(delta=a - mb, width=width, present=bool(a - mb > width))
    outside = outside_questions(part, classes, K, pred)
    return dict(q=part.q, G=part.G, kappa=kappa, kappa0=k0, kappa0_plus_w=k0 + w0, low_confidence=low, best_class=b, best_m=float(m[b]), m=[float(x) for x in m], soft=soft,
                K=sorted(K), R_class=(r_idx[0] if r_idx else None), floor_ok=floor_ok, result=result, memory_gap=gap, outside=outside, pred=pred)


def outside_questions(part: Part, classes: list[Cls], K: set, pred: np.ndarray) -> dict:
    if not K:
        return dict(n=0)
    ok = np.zeros(part.q, bool)
    for i in K:
        ok |= pred == classes[i].answer
    out = ~ok
    n = int(out.sum())
    tab: dict = {}
    for r, mk, y, a, ne in zip(part.role[out], part.marked[out], part.y[out], pred[out], part.nev[out]):
        key = f"{r}|{'標識あり' if mk else '標識なし'}|R={ANS[y]}|学習器={ANS[a]}|件数={ne}"
        tab[key] = tab.get(key, 0) + 1
    return dict(n=n, frac=n / part.q, table=dict(sorted(tab.items(), key=lambda kv: -kv[1])[:40]))


def sign_count(part: Part, before_ok: np.ndarray, after_ok: np.ndarray) -> tuple[int, int, bool]:
    """継続領域の崩れ: 前に合致して後に外れる問いが多い組の数 x、逆の組の数 y。x - y > 1.645 sqrt(x + y) で崩れ。"""
    lost = before_ok & ~after_ok
    gain = ~before_ok & after_ok
    n = part.gid.max() + 1
    gl = np.bincount(part.gid, weights=lost, minlength=n)
    gg = np.bincount(part.gid, weights=gain, minlength=n)
    x, y = int((gl > gg).sum()), int((gg > gl).sum())
    return x, y, bool(x - y > Z * math.sqrt(x + y)) if x + y else False


def synthetic_probs(ans: np.ndarray, conf: float = 0.99) -> np.ndarray:
    p = np.full((len(ans), 4), (1 - conf) / 3)
    p[np.arange(len(ans)), ans] = conf
    return p


def noisy_answers(r_vec: np.ndarray, eps: float, rng: np.random.Generator) -> np.ndarray:
    flip = rng.random(len(r_vec)) < eps
    return np.where(flip, rng.integers(0, 4, len(r_vec)), r_vec)


def derive_t(part: Part, cands: dict[str, np.ndarray], r_vec: np.ndarray, eps: float = EPS, n_trials: int = N_TRIALS, seed: int = T_SEED, t_max: int = 60) -> dict:
    """併合の下限 t: ε の R 学習器が n_trials 回のうち 95% 以上で R 一致になる最小の整数 ( 下限 3 )。"""
    rng = np.random.default_rng(seed)
    answers = [noisy_answers(r_vec, eps, rng) for _ in range(n_trials)]
    probs = [synthetic_probs(a) for a in answers]
    rates = {}
    prep = prepare(part, cands, r_vec)
    for t in range(T_MIN, t_max + 1):
        classes = merge(prep, t)
        hits = 0
        for p in probs:
            hits += judge(part, classes, p, None)["result"] == "R 一致"
        rates[t] = hits / n_trials
        if hits / n_trials >= 0.95:
            return dict(t=t, rates=rates, seed=seed, trials=n_trials, eps=eps)
    return dict(t=None, rates=rates, seed=seed, trials=n_trials, eps=eps)
