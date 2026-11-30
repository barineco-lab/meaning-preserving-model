"""Stage 1A Candidate 1: Binding information linear readout + readout/gradient diagnostics.

Evaluates linear probes on frozen and learned representations (`a`, `g`, `ag`, `h`, `c`, `ch`,
`wg`, `wc`, `wg_plus_wc`) across:
  - P1: Within-sentence binding (`EV` obj/period -> same-sentence actor, 7-way), overall & by sentence index
  - P2: Cross-sentence food-to-actor binding at `REFS`/`BELP` (`noun`/`period` -> latest actor y of F, 7-way)
  - P3: Cross-sentence entity-food match at `QREL` (`qnoun`/`q_end` -> has_event(qp, F), binary Layer O vs none)
  - P4: Cross-sentence order binding at `QREL` (`qnoun`/`q_end` -> is_later(qp, F) given has_event, binary)
  - P5: Cross-sentence person-to-food recall at `QREL` (`qactor`/`qnoun`/`q_end` -> food_of(qp), 6-way)
  - P6: Sanity check at `q_end` -> `marked` (`sono`, binary)

Includes built-in structural control (`MMU` where `g` and `h` cannot cross sentence boundaries)
and explicit surface-cue baseline. Uses strictly group-disjoint 5-fold CV with nested lambda selection.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
from typing import Any

import numpy as np
import torch

from ..curriculum import evalsets as EV
from ..curriculum import learn as LN
from ..curriculum import run as R
from ..curriculum.cond import parse
from ..model.model import Model, pad_batch
from ..r1s import run as R1S
from ..run import ident as I
from ..train import losses as LS
from ..world import vocab as V
from . import run_models as RM

PERSONS = tuple(LN.PJ)  # 7 canonical persons
PERSON_IDX = {p: i for i, p in enumerate(PERSONS)}
FOODS = tuple(LN.FJ)    # 6 canonical foods
FOOD_IDX = {f: i for i, f in enumerate(FOODS)}
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
REPS = ("a", "g", "ag", "h", "c", "ch", "wg", "wc", "wg_plus_wc")


def extract_ref_positions(item) -> dict[str, Any]:
    """Extract exact 1-based token positions (accounting for BOS at 0) and ground-truth labels."""
    toks = item.case.toks[: item.case.q_end + 1]
    seq = item.meta["seq"]
    F = item.meta["F"]
    qp = item.meta["qp"]

    # Verify qp occurs exactly once in seq for mid/bind items.
    qp_foods = [f for a, f in seq if a == qp]
    assert len(qp_foods) == 1, f"Expected unique event for qp={qp} in seq={seq}"
    food_of_qp = qp_foods[0]

    # Latest and earlier actors of F.
    f_actors = [a for a, f in seq if f == F]
    assert len(f_actors) == 2, f"Expected 2 actors for F={F} in seq={seq}"
    x_earlier, y_latest = f_actors[0], f_actors[1]

    ev_objs: list[tuple[int, int, int]] = []      # (pos, sent_idx, actor_cls)
    ev_periods: list[tuple[int, int, int]] = []   # (pos, sent_idx, actor_cls)
    refs_noun = None
    refs_period = None
    q_actor = None
    q_noun = None
    q_end = item.case.q_end + 1  # BOS shifts by +1

    ev_by_sent: dict[int, dict[str, int]] = {}
    for idx, t in enumerate(toks):
        pos = idx + 1
        if t.stype == "EV":
            d = ev_by_sent.setdefault(t.sent, {})
            if t.slot == "actor":
                d["actor"] = PERSON_IDX[t.sym]
            elif t.slot == "obj":
                d["obj_pos"] = pos
            elif t.sym == "。":
                d["period_pos"] = pos
        elif t.stype in ("REFS", "BELP"):
            if t.slot == "noun":
                refs_noun = pos
            elif t.sym == "。":
                refs_period = pos
        elif t.stype == "QREL":
            if t.slot == "qactor":
                q_actor = pos
            elif t.slot == "qnoun":
                q_noun = pos

    assert len(ev_by_sent) == len(seq), f"EV sentence count mismatch: {len(ev_by_sent)} vs {len(seq)}"
    for s_idx in sorted(ev_by_sent):
        d = ev_by_sent[s_idx]
        assert d["actor"] == PERSON_IDX[seq[s_idx][0]], "EV actor mismatch with meta seq"
        ev_objs.append((d["obj_pos"], s_idx, d["actor"]))
        ev_periods.append((d["period_pos"], s_idx, d["actor"]))

    assert refs_noun is not None and refs_period is not None
    assert q_actor is not None and q_noun is not None

    return dict(
        ev_objs=ev_objs,
        ev_periods=ev_periods,
        refs_noun=refs_noun,
        refs_period=refs_period,
        q_actor=q_actor,
        q_noun=q_noun,
        q_end=q_end,
        y_latest=PERSON_IDX[y_latest],
        x_earlier=PERSON_IDX[x_earlier],
        food_of_qp=FOOD_IDX[food_of_qp],
        has_event=int(item.role in ("later", "earlier")),
        is_later=int(item.role == "later") if item.role in ("later", "earlier") else -1,
        role_cls=("later", "earlier", "none").index(item.role),
        marked=int(item.marked),
        qp_cls=PERSON_IDX[qp],
        f_cls=FOOD_IDX[F],
        n_events=len(seq),
        group_key=repr(item.content),
    )


def load_ckpt_model(path: str) -> tuple[Model, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cond = parse(ck["cond"])
    m = Model("plain", ck["train"], position=cond.position, unit=cond.unit)
    m.load_state_dict(ck["state_dict"])
    m.eval()
    return m, ck


@torch.no_grad()
def collect_representations(model: Model, es: EV.EvalSet, batch: int = 256) -> dict[str, Any]:
    """Forward pass capturing all layer representations at exact diagnostic token positions."""
    model.eval()
    infos = [extract_ref_positions(it) for it in es.items]
    n_items = len(es.items)

    # Pre-allocate per-item probe arrays (N, dim) and per-event arrays.
    # D = 48, ag = 96.
    D = model.literal.Lam.shape[1]
    dims = {k: (2 * D if k == "ag" else D) for k in REPS}
    pos_keys = ("refs_noun", "refs_period", "q_actor", "q_noun", "q_end")
    item_feats = {pk: {rk: np.zeros((n_items, dims[rk]), dtype=np.float32) for rk in REPS} for pk in pos_keys}

    # For within-sentence binding, deduplicate unique contexts (content, marked) or take one doc per (group_key, marked=True)
    # so identical event prefixes aren't repeated 6x across questions!
    ev_doc_mask = np.zeros(n_items, dtype=bool)
    seen_ctx: set[str] = set()
    for i, inf in enumerate(infos):
        if inf["marked"] == 1 and inf["group_key"] not in seen_ctx:
            seen_ctx.add(inf["group_key"])
            ev_doc_mask[i] = True

    ev_obj_feats: dict[str, list[np.ndarray]] = {rk: [] for rk in REPS}
    ev_per_feats: dict[str, list[np.ndarray]] = {rk: [] for rk in REPS}
    ev_actor_y: list[int] = []
    ev_sent_idx: list[int] = []
    ev_groups: list[str] = []

    norm_stats = dict(wg_qend=[], wc_qend=[], wg_nonq=[], wc_nonq=[], cos_wg_wc_qend=[])

    order = sorted(range(n_items), key=lambda i: len(es.ids[i]))
    for s in range(0, n_items, batch):
        idx = order[s: s + batch]
        ids, lens = pad_batch([es.ids[i] for i in idx])
        local, pi = model.masks(ids)
        z, aux = model(ids, lens, use_judge=True, return_all=True)
        a = aux["a"]
        g = aux["g"]
        h = aux["h"]
        c = aux["c"]
        ch = model.common.ln(model.common.layer_b(c, pi))
        wg = model.W_G(g)
        wc = model.W_C(ch)
        reps_t = dict(
            a=a,
            g=g,
            ag=torch.cat([a, g], dim=-1),
            h=h,
            c=c,
            ch=ch,
            wg=wg,
            wc=wc,
            wg_plus_wc=wg + wc,
        )
        reps_np = {rk: t.cpu().numpy() for rk, t in reps_t.items()}

        for r, i in enumerate(idx):
            inf = infos[i]
            L = int(lens[r])
            assert inf["q_end"] == L - 1, f"q_end {inf['q_end']} != L-1 {L-1}"
            for pk in pos_keys:
                p = inf[pk]
                for rk in REPS:
                    item_feats[pk][rk][i] = reps_np[rk][r, p]
            # Norm diagnostics
            wg_q = reps_np["wg"][r, inf["q_end"]]
            wc_q = reps_np["wc"][r, inf["q_end"]]
            n_wg = float(np.linalg.norm(wg_q))
            n_wc = float(np.linalg.norm(wc_q))
            norm_stats["wg_qend"].append(n_wg)
            norm_stats["wc_qend"].append(n_wc)
            norm_stats["cos_wg_wc_qend"].append(float(np.dot(wg_q, wc_q) / (n_wg * n_wc + 1e-12)))
            if L > 2:
                norm_stats["wg_nonq"].append(float(np.linalg.norm(reps_np["wg"][r, 1: L - 1], axis=-1).mean()))
                norm_stats["wc_nonq"].append(float(np.linalg.norm(reps_np["wc"][r, 1: L - 1], axis=-1).mean()))

            if ev_doc_mask[i]:
                for (opos, s_idx, a_cls), (ppos, _, _) in zip(inf["ev_objs"], inf["ev_periods"]):
                    for rk in REPS:
                        ev_obj_feats[rk].append(reps_np[rk][r, opos])
                        ev_per_feats[rk].append(reps_np[rk][r, ppos])
                    ev_actor_y.append(a_cls)
                    ev_sent_idx.append(s_idx)
                    ev_groups.append(inf["group_key"])

    ev_data = dict(
        obj={rk: np.stack(v, axis=0) for rk, v in ev_obj_feats.items()},
        period={rk: np.stack(v, axis=0) for rk, v in ev_per_feats.items()},
        actor_y=np.array(ev_actor_y, dtype=np.int64),
        sent_idx=np.array(ev_sent_idx, dtype=np.int64),
        groups=np.array(ev_groups),
    )
    norms = {k: float(np.mean(v)) for k, v in norm_stats.items() if v}
    norms["wc_over_wg_qend"] = norms["wc_qend"] / (norms["wg_qend"] + 1e-12)
    norms["wc_over_wg_nonq"] = norms["wc_nonq"] / (norms["wg_nonq"] + 1e-12)
    return dict(infos=infos, item_feats=item_feats, ev_data=ev_data, norms=norms)


def assign_group_folds(groups: np.ndarray, n_folds: int = 5) -> np.ndarray:
    """Deterministic group-disjoint fold assignment by SHA-256 of group key."""
    folds = np.zeros(len(groups), dtype=np.int64)
    cache: dict[str, int] = {}
    for i, g in enumerate(groups):
        gs = str(g)
        if gs not in cache:
            cache[gs] = int(hashlib.sha256(gs.encode("utf-8")).hexdigest()[:8], 16) % n_folds
        folds[i] = cache[gs]
    return folds


def _ridge_fit_predict(X_tr: np.ndarray, Y_tr: np.ndarray, X_te: np.ndarray, lam: float, sample_weight: np.ndarray | None = None) -> np.ndarray:
    """Closed-form standardized ridge regression in feature space (d <= 128 -> O(d^3) instant)."""
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Xt = (X_tr - mu) / sd
    Xv = (X_te - mu) / sd
    d = Xt.shape[1]
    if sample_weight is not None:
        sw = sample_weight[:, None]
        w_sum = float(sample_weight.sum())
        y_mean = (sw * Y_tr).sum(axis=0, keepdims=True) / w_sum
        Yc = Y_tr - y_mean
        Xt_w = Xt * np.sqrt(sw)
        Yc_w = Yc * np.sqrt(sw)
        A = Xt_w.T @ Xt_w + lam * np.eye(d, dtype=np.float64)
        B = Xt_w.T @ Yc_w
    else:
        y_mean = Y_tr.mean(axis=0, keepdims=True)
        Yc = Y_tr - y_mean
        A = Xt.T @ Xt + lam * np.eye(d, dtype=np.float64)
        B = Xt.T @ Yc
    W = np.linalg.solve(A, B)
    return Xv @ W + y_mean


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    recalls = []
    for c in range(n_classes):
        sel = y_true == c
        if sel.sum() > 0:
            recalls.append(float((y_pred[sel] == c).mean()))
    return float(np.mean(recalls))


def cv_linear_probe(
    X: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
    n_classes: int,
    n_folds: int = 5,
    balanced: bool = False,
) -> dict[str, Any]:
    """Group-disjoint 5-fold CV with nested lambda selection + fixed lambda=1.0."""
    X64 = X.astype(np.float64)
    folds = assign_group_folds(groups, n_folds)
    Y_oh = np.eye(n_classes, dtype=np.float64)[y]

    def eval_lambda(tr_mask: np.ndarray, te_mask: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
        sw = None
        if balanced:
            cnt = np.bincount(y[tr_mask], minlength=n_classes).astype(np.float64)
            inv = np.where(cnt > 0, 1.0 / np.maximum(cnt, 1.0), 0.0)
            sw = inv[y[tr_mask]]
            sw = sw * (len(sw) / sw.sum())
        scores = _ridge_fit_predict(X64[tr_mask], Y_oh[tr_mask], X64[te_mask], lam, sample_weight=sw)
        pred = scores.argmax(axis=1)
        metric = balanced_accuracy(y[te_mask], pred, n_classes) if balanced else float((pred == y[te_mask]).mean())
        return pred, metric

    preds_nested = np.zeros(len(y), dtype=np.int64)
    preds_lam1 = np.zeros(len(y), dtype=np.int64)
    chosen_lams = []

    for f in range(n_folds):
        te = folds == f
        tr = ~te
        # Inner CV over remaining folds to pick lambda with zero test leakage.
        inner_folds = sorted(set(folds[tr].tolist()))
        best_lam, best_score = LAMBDAS[1], -1.0
        for lam in LAMBDAS:
            inner_scores = []
            for inf in inner_folds:
                i_te = folds == inf
                i_tr = tr & ~i_te
                _, sc = eval_lambda(i_tr, i_te, lam)
                inner_scores.append(sc)
            mean_sc = float(np.mean(inner_scores))
            if mean_sc > best_score:
                best_score = mean_sc
                best_lam = lam
        chosen_lams.append(best_lam)
        preds_nested[te], _ = eval_lambda(tr, te, best_lam)
        preds_lam1[te], _ = eval_lambda(tr, te, 1.0)

    return dict(
        n=int(len(y)),
        n_groups=int(len(set(groups.tolist()))),
        n_classes=n_classes,
        chance=round(1.0 / n_classes, 4),
        acc=float((preds_nested == y).mean()),
        bal_acc=balanced_accuracy(y, preds_nested, n_classes),
        acc_lam1=float((preds_lam1 == y).mean()),
        bal_acc_lam1=balanced_accuracy(y, preds_lam1, n_classes),
        chosen_lams=chosen_lams,
    )


def surface_cue_features(es: EV.EvalSet, infos: list[dict[str, Any]]) -> np.ndarray:
    """Explicit surface-cue baseline (token bag-of-counts + qp + F + marked + doc length)."""
    n_sym = V.N_SYM
    X = np.zeros((len(es.items), n_sym + len(PERSONS) + len(FOODS) + 2), dtype=np.float32)
    for i, (ids, inf) in enumerate(zip(es.ids, infos)):
        for tid in ids:
            X[i, tid] += 1.0
        X[i, n_sym + inf["qp_cls"]] = 1.0
        X[i, n_sym + len(PERSONS) + inf["f_cls"]] = 1.0
        X[i, n_sym + len(PERSONS) + len(FOODS)] = float(inf["marked"])
        X[i, n_sym + len(PERSONS) + len(FOODS) + 1] = float(len(ids))
    return X


def gradient_signal_diagnostic(model: Model, stage: str = "bind", n_batches: int = 20, seed: int = 777) -> dict[str, float]:
    """Measure exact l_text gradient norm on concept params from answer token vs non-answer tokens."""
    model.train()
    rng = random.Random(seed)
    params = list(model.scope_params()["概念"])
    ans_norms, nonans_norms, total_norms, cosines = [], [], [], []

    for _ in range(n_batches):
        items = [LN.sample_item(rng, "ref", stage) for _ in range(32)]
        docs = [LN.doc_ids(it) for it in items]
        ids, lens = pad_batch(docs)
        # Identify answer token position in shifted target ids[:, 1:]
        # Full doc ends with [..., q_end="。", ans, "。"], so ans is at lens - 2 in ids,
        # which is target index lens - 3 in ids[:, 1:] (predicted from z[:, lens - 3]).
        z, _ = model(ids, lens, use_judge=True)
        nll = torch.nn.functional.cross_entropy(
            z[:, :-1].reshape(-1, z.shape[-1]),
            ids[:, 1:].reshape(-1),
            ignore_index=0,
            reduction="none",
        ).reshape(ids.shape[0], ids.shape[1] - 1)
        valid = ids[:, 1:] != 0
        ans_mask = torch.zeros_like(valid)
        for b in range(len(items)):
            # Locate the unique answer token right after q_end (trailing EOS may follow final period).
            seq_b = ids[b, : int(lens[b])].tolist()
            ans_tok_indices = [pos for pos, tid in enumerate(seq_b) if tid in I.ANS_IDS]
            assert len(ans_tok_indices) == 1, f"Expected 1 answer token in doc, got {ans_tok_indices}"
            ans_pos = ans_tok_indices[0] - 1  # index in shifted target ids[:, 1:]
            ans_mask[b, ans_pos] = True
        nonans_mask = valid & ~ans_mask
        denom = valid.sum().float()

        loss_ans = (nll * ans_mask).sum() / denom
        loss_nonans = (nll * nonans_mask).sum() / denom

        g_ans = torch.autograd.grad(loss_ans, params, retain_graph=True, allow_unused=True)
        g_non = torch.autograd.grad(loss_nonans, params, retain_graph=False, allow_unused=True)
        v_ans = torch.cat([g.reshape(-1) for g in g_ans if g is not None])
        v_non = torch.cat([g.reshape(-1) for g in g_non if g is not None])
        na = float(v_ans.norm())
        nn_ = float(v_non.norm())
        nt = float((v_ans + v_non).norm())
        cos = float(torch.dot(v_ans, v_non) / (na * nn_ + 1e-12))
        ans_norms.append(na)
        nonans_norms.append(nn_)
        total_norms.append(nt)
        cosines.append(cos)

    model.eval()
    ma = float(np.mean(ans_norms))
    mn = float(np.mean(nonans_norms))
    return dict(
        stage=stage,
        n_batches=n_batches,
        grad_norm_answer=ma,
        grad_norm_non_answer=mn,
        grad_norm_total=float(np.mean(total_norms)),
        answer_to_nonanswer_ratio=ma / (mn + 1e-12),
        grad_cosine_ans_nonans=float(np.mean(cosines)),
    )


def evaluate_checkpoint(ckpt_file: str, datasets: dict[str, EV.EvalSet]) -> dict[str, Any]:
    model, ck = load_ckpt_model(ckpt_file)
    out: dict[str, Any] = dict(
        name=ck["name"],
        cond=ck["cond"],
        total=ck["total"],
        hash_fixed=ck["hash_fixed"],
        hash_concept=ck["hash_concept"],
        datasets={},
    )
    if ck["total"] in (15100, 18875, 22650):
        out["gradient_diag_bind"] = gradient_signal_diagnostic(model, stage="bind", n_batches=16)

    for ds_name, es in datasets.items():
        col = collect_representations(model, es)
        infos = col["infos"]
        groups = np.array([inf["group_key"] for inf in infos])
        y_latest = np.array([inf["y_latest"] for inf in infos])
        has_ev = np.array([inf["has_event"] for inf in infos])
        is_lat = np.array([inf["is_later"] for inf in infos])
        role_cls = np.array([inf["role_cls"] for inf in infos])
        food_qp = np.array([inf["food_of_qp"] for inf in infos])
        marked = np.array([inf["marked"] for inf in infos])

        # Deduplicate contexts for P2 (REFS doesn't depend on question! Keep marked=True & False once per content)
        p2_mask = np.zeros(len(infos), dtype=bool)
        seen_p2: set[tuple[str, int]] = set()
        for i, inf in enumerate(infos):
            key = (inf["group_key"], inf["marked"])
            if key not in seen_p2:
                seen_p2.add(key)
                p2_mask[i] = True

        # Subset for P4 (later vs earlier)
        p4_mask = is_lat >= 0

        ds_res: dict[str, Any] = dict(
            n_items=len(infos),
            n_unique_contexts=int(len(set(groups.tolist()))),
            norms=col["norms"],
            probes={},
        )

        # P1: Within-sentence binding (overall and by sentence index 0, 1, >=2)
        ev = col["ev_data"]
        for tok_kind in ("obj", "period"):
            p1_all = {}
            p1_by_sent: dict[str, dict] = {}
            for rk in REPS:
                p1_all[rk] = cv_linear_probe(ev[tok_kind][rk], ev["actor_y"], ev["groups"], len(PERSONS))
            for s_label, s_mask in (("sent0", ev["sent_idx"] == 0), ("sent1", ev["sent_idx"] == 1), ("sent2p", ev["sent_idx"] >= 2)):
                if s_mask.sum() >= 35:
                    p1_by_sent[s_label] = {
                        rk: cv_linear_probe(ev[tok_kind][rk][s_mask], ev["actor_y"][s_mask], ev["groups"][s_mask], len(PERSONS))
                        for rk in ("a", "g", "h", "c", "ch")
                    }
            ds_res["probes"][f"P1_within_sent_{tok_kind}"] = dict(all=p1_all, by_sent=p1_by_sent)

        # P2: REFS/BELP -> y_latest (7-way)
        for pk in ("refs_noun", "refs_period"):
            ds_res["probes"][f"P2_{pk}_to_ylatest"] = {
                rk: cv_linear_probe(col["item_feats"][pk][rk][p2_mask], y_latest[p2_mask], groups[p2_mask], len(PERSONS))
                for rk in REPS
            }

        # P3: cross-sentence event presence linear probe
        for pk in ("q_noun", "q_end"):
            ds_res["probes"][f"P3_{pk}_has_event"] = {
                rk: cv_linear_probe(col["item_feats"][pk][rk], has_ev, groups, 2, balanced=True)
                for rk in REPS
            }

        # P4: cross-sentence recency (is_later) linear probe
        for pk in ("q_noun", "q_end"):
            ds_res["probes"][f"P4_{pk}_is_later"] = {
                rk: cv_linear_probe(col["item_feats"][pk][rk][p4_mask], is_lat[p4_mask], groups[p4_mask], 2, balanced=True)
                for rk in REPS
            }

        # P4b: 3-way role (later / earlier / none) at q_end
        ds_res["probes"]["P4b_q_end_role3"] = {
            rk: cv_linear_probe(col["item_feats"]["q_end"][rk], role_cls, groups, 3, balanced=True)
            for rk in REPS
        }

        # P5: food attribute of query person linear probe
        for pk in ("q_actor", "q_noun", "q_end"):
            ds_res["probes"][f"P5_{pk}_food_of_qp"] = {
                rk: cv_linear_probe(col["item_feats"][pk][rk], food_qp, groups, len(FOODS))
                for rk in REPS
            }

        # P6: Sanity check (q_end -> marked)
        ds_res["probes"]["P6_q_end_marked"] = {
            rk: cv_linear_probe(col["item_feats"]["q_end"][rk], marked, groups, 2, balanced=True)
            for rk in ("a", "g", "h", "c", "ch", "wg", "wc")
        }

        # Surface-cue baseline (computed once per dataset, deterministic)
        X_surf = surface_cue_features(es, infos)
        ds_res["surface_baseline"] = dict(
            P2_ylatest=cv_linear_probe(X_surf[p2_mask], y_latest[p2_mask], groups[p2_mask], len(PERSONS)),
            P3_has_event=cv_linear_probe(X_surf, has_ev, groups, 2, balanced=True),
            P4_is_later=cv_linear_probe(X_surf[p4_mask], is_lat[p4_mask], groups[p4_mask], 2, balanced=True),
            P5_food_of_qp=cv_linear_probe(X_surf, food_qp, groups, len(FOODS)),
            P6_marked=cv_linear_probe(X_surf, marked, groups, 2, balanced=True),
        )
        out["datasets"][ds_name] = ds_res
    return out


def run_all_probes(gen: int = RM.CALIB[0], train: int = RM.CALIB[1]) -> dict[str, Any]:
    torch.set_num_threads(4)
    os.makedirs(RM.REC_DIR, exist_ok=True)
    # Build just the two ref datasets directly (fast, no need to build excl/complex!)
    es_mid = EV.make_evalset("M", "ref", EV.build_mid("ref"), EV.prefix_ids_item)
    es_bind = R1S.bind_adapt_sets()[("bind", "ref")]
    datasets = dict(mid_ref=es_mid, bind_ref=es_bind)

    targets = [
        ("MM_diag", 0),
        ("MM_diag", 15100),
        ("MM_diag", 22650),
        ("MMU_diag", 0),
        ("MMU_diag", 15100),
        ("MMU_diag", 22650),
        ("MMS_ext7550", 18875),
        ("MMS_ext7550", 22650),
    ]
    results = {}
    for name, step in targets:
        path = RM.ckpt_path(name, step, gen, train)
        if not os.path.exists(path):
            print(f"[probe] SKIP missing checkpoint {path}", flush=True)
            continue
        key = f"{name}@{step}"
        print(f"[probe] Evaluating {key} ...", flush=True)
        results[key] = evaluate_checkpoint(path, datasets)
        # Compact console summary
        m = results[key]["datasets"]["mid_ref"]
        p1 = m["probes"]["P1_within_sent_obj"]["all"]
        p3 = m["probes"]["P3_q_end_has_event"]
        p4 = m["probes"]["P4_q_end_is_later"]
        p5 = m["probes"]["P5_q_end_food_of_qp"]
        print(
            f"  {key} [mid_ref] "
            f"P1(obj->actor): g={p1['g']['acc']:.3f} h={p1['h']['acc']:.3f} c={p1['c']['acc']:.3f} | "
            f"P3(has_ev bal): g={p3['g']['bal_acc']:.3f} h={p3['h']['bal_acc']:.3f} c={p3['c']['bal_acc']:.3f} ch={p3['ch']['bal_acc']:.3f} | "
            f"P4(is_lat bal): g={p4['g']['bal_acc']:.3f} h={p4['h']['bal_acc']:.3f} c={p4['c']['bal_acc']:.3f} ch={p4['ch']['bal_acc']:.3f} | "
            f"P5(food_qp): g={p5['g']['acc']:.3f} h={p5['h']['acc']:.3f} c={p5['c']['acc']:.3f} ch={p5['ch']['acc']:.3f}",
            flush=True,
        )

    out_path = os.path.join(RM.REC_DIR, "candidate1_probes.json")
    I.j_save(out_path, results)
    print(f"[probe] Saved -> {out_path}", flush=True)
    return results


def main(argv: list[str]) -> None:
    gen = int(argv[0]) if len(argv) > 0 else RM.CALIB[0]
    train = int(argv[1]) if len(argv) > 1 else RM.CALIB[1]
    run_all_probes(gen, train)


if __name__ == "__main__":
    main(sys.argv[1:])
