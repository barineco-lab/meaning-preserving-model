from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

TOL = 0.99
NA = 4


@dataclass
class EvalData:
    X: np.ndarray
    y: np.ndarray
    marked: np.ndarray
    w: np.ndarray
    mask: np.ndarray
    balance: bool = False


def _weights(ev: EvalData) -> tuple[np.ndarray, np.ndarray]:
    marked = ev.marked & ev.mask
    wy = np.where(marked, ev.w, 0.0)
    if ev.balance:
        cnt = np.bincount(ev.y[marked], minlength=NA).astype(float)
        wy = np.where(marked, 1.0 / np.maximum(cnt[ev.y], 1), 0.0)
    wn = np.where((~ev.marked) & ev.mask, ev.w, 0.0)
    return wy / wy.sum(), wn / wn.sum()


def fallback(y: np.ndarray, marked: np.ndarray) -> np.ndarray:
    return np.array([np.bincount(y[marked == m], minlength=NA).argmax() if (marked == m).any() else 0 for m in (0, 1)])


@dataclass
class ScanResult:
    names: list
    fit_A: np.ndarray
    fit_B: np.ndarray
    consistent: np.ndarray
    metrics: dict = field(default_factory=dict)


def scan(XA, yA, mA, XB, yB, mB, evals: dict[str, EvalData], pairs: list[tuple[int, np.ndarray]], K: int, ext: bool, keep_pred: bool = False) -> dict:
    """特徴の列の対 ( 1 個の場合は同じ列 ) ごとに、学習の標本 A で最頻の答えの表を作り、同じ分布の別の標本 B と評価の集合で予測する。"""
    cells = K * K * (2 if ext else 1)
    fb = fallback(yA, mA)
    wts = {k: _weights(e) for k, e in evals.items()}
    rows = []
    for i, js in pairs:
        nj = len(js)
        offs = (np.arange(nj) * cells)[None, :]

        def code(X, m):
            c = X[:, i, None].astype(np.int64) * K + X[:, js]
            if ext:
                c = c + m[:, None].astype(np.int64) * K * K
            return c

        cA = code(XA, mA)
        cnt = np.bincount((cA + offs).ravel() * NA + np.repeat(yA, nj).reshape(len(yA), nj).ravel(), minlength=nj * cells * NA).reshape(nj, cells, NA)
        tab = cnt.argmax(-1)
        seen = cnt.sum(-1) > 0

        def predict(X, m):
            c = code(X, m)
            p = tab[np.arange(nj)[None, :], c]
            s = seen[np.arange(nj)[None, :], c]
            return np.where(s, p, fb[m][:, None]), s

        pA, _ = predict(XA, mA)
        pB, sB = predict(XB, mB)
        fitA = (pA == yA[:, None]).mean(0)
        fitB = (pB == yB[:, None]).mean(0)
        ok = (fitA >= TOL) & (fitB >= TOL)
        rec = dict(i=i, js=js, fitA=fitA, fitB=fitB, unseenB=1 - sB.mean(0), consistent=ok, ev={})
        if ok.any():
            sel = np.where(ok)[0]
            for name, e in evals.items():
                c = e.X[:, i, None].astype(np.int64) * K + e.X[:, js[sel]]
                if ext:
                    c = c + e.marked[:, None].astype(np.int64) * K * K
                p = tab[sel[None, :], c]
                s = seen[sel[None, :], c]
                p = np.where(s, p, fb[e.marked.astype(int)][:, None])
                okm = p == e.y[:, None]
                wy, wn = wts[name]
                a_y, a_n = wy @ okm, wn @ okm
                mism = 1 - okm[e.mask].mean(0)
                sm = s[e.mask]
                seen_n = np.maximum(sm.sum(0), 1)
                mism_seen = ((~okm[e.mask]) & sm).sum(0) / seen_n
                rec["ev"][name] = dict(a_y=a_y, a_n=a_n, mismatch=mism, unseen=1 - sm.mean(0), mismatch_seen=mism_seen)
                if keep_pred:
                    rec["ev"][name]["pred"] = p.astype(np.int8)
                    rec["sel"] = sel
        rows.append(rec)
    return dict(rows=rows)


def summarize(res: dict, feat_names: list[str], single: bool, ext: bool, evals: list[str], tol: float = 0.01, list_top: int = 6) -> dict:
    fitA, fitB, names, metrics = [], [], [], {k: dict(a_y=[], a_n=[], mismatch=[], unseen=[], mismatch_seen=[]) for k in evals}
    best = (0.0, None)
    for rec in res["rows"]:
        f = np.minimum(rec["fitA"], rec["fitB"])
        k = int(f.argmax())
        if f[k] > best[0]:
            best = (float(f[k]), (rec["i"], int(rec["js"][k])))
        sel = np.where(rec["consistent"])[0]
        for s in sel:
            names.append((rec["i"], int(rec["js"][s])))
        for e in evals:
            if sel.size:
                for key in ("a_y", "a_n", "mismatch", "unseen", "mismatch_seen"):
                    metrics[e][key].append(rec["ev"][e][key])
    n = len(names)
    fits = []
    for rec in res["rows"]:
        for s_ in np.where(rec["consistent"])[0]:
            fits.append((float(min(rec["fitA"][s_], rec["fitB"][s_])), (rec["i"], int(rec["js"][s_]))))
    fits.sort(key=lambda x: -x[0])
    out = dict(n_consistent=n, consistent_examples=[dict(fit=f, rule=rule_name(r, feat_names, single, ext)) for f, r in fits[:list_top]], best_fit=best[0], best_rule=None if best[1] is None else rule_name(best[1], feat_names, single, ext), evals={})
    for e in evals:
        if not n:
            out["evals"][e] = None
            continue
        m = {k: np.concatenate(v) for k, v in metrics[e].items()}
        minag = np.minimum(m["a_y"], m["a_n"])
        bad = m["mismatch"] > tol
        classes: dict = {}
        for idx in np.where(bad)[0]:
            key = (round(float(m["a_y"][idx]), 3), round(float(m["a_n"][idx]), 3), round(float(m["mismatch"][idx]), 3))
            classes.setdefault(key, []).append(idx)
        cls = sorted(classes.items(), key=lambda kv: -kv[1].__len__())
        listing = [dict(a_y=k[0], a_n=k[1], mismatch=k[2], n_rules=len(v), example=rule_name(names[v[0]], feat_names, single, ext)) for k, v in cls[:list_top]]
        out["evals"][e] = dict(min_an_ay=[float(minag.min()), float(minag.max())], O3=[float(m["a_y"].min()), float(m["a_y"].max())],
                               mismatch=[float(m["mismatch"].min()), float(m["mismatch"].max())], mismatch_seen=[float(m["mismatch_seen"].min()), float(m["mismatch_seen"].max())],
                               identified_on_seen=bool(not (m["mismatch_seen"] > tol).any()), n_disagree=int(bad.sum()), n_classes=len(classes), unseen_max=float(m["unseen"].max()),
                               identified=bool(not bad.any()), disagreeing_examples=listing)
    return out


def rule_name(pair: tuple[int, int], feat_names: list[str], single: bool, ext: bool) -> str:
    a = feat_names[pair[0]]
    s = a if single or pair[0] == pair[1] else f"{a}, {feat_names[pair[1]]}"
    return ("marked + " if ext else "") + s
