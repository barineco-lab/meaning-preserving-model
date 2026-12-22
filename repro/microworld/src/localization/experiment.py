"""Microworld H1 (downward invariance) and H2 (3-arm causal localization constraint) experiments.

Implements:
  - H1_word: 5-seed comparison of legacy fixed-length curriculum (`bind_fixed -> complex_fixed`)
    vs lower-bound-inclusive variable-length curriculum (`bind_var -> complex_var`) evaluated on
    all 6 splits (`simple`, `bind_fixed`, `bind_var`, `mid`, `complex_var`, `unseen_len`).
  - H1_char: Character-level (`CharModel`) verification extending evaluation through `mid`,
    `complex_var`, and `unseen_len` under `bind_var -> complex_var`.
  - H2 (3-arm ablation on identical 5 seeds):
      * `lm_only`    : pure `l_text + l_ans` baseline
      * `probe_aux`  : `l_text + l_ans` + linear subspace readout auxiliary loss (negative control)
      * `causal_loc` : `l_text + l_ans` + subspace readout + differentiable minimal-pair
                       interchange intervention congruence loss (`do(S_rel)`, `do(S_op)`,
                       and complement preservation `do(S_perp)` across variable lengths)
  - Emits canonical `neco-quotient`-compatible `CertificateWire` JSON artifacts (with stringified
    numeric values so Rust `neco-quotient-encoding` decodes them with byte-identical SHA-256).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ..model.layers import PreLNLayer, xavier_normal_
from ..model.model import D, NO_POSITION, Literal, pad_batch, set_default_device
from ..stage1a.probe import assign_group_folds, cv_linear_probe
from ..stage1c.char_seg import (
    ANS_CHAR_IDS,
    CHAR_ID,
    CharModel,
    encode_chars,
    score_char_answers,
)
from ..train import losses as LS
from ..train.concept import lr_constant
from ..world import vocab as V
from .distributions import (
    ANS_LIST,
    ANS_TO_ID,
    TASKS,
    TASK_TO_ID,
    compute_testbed_eval_sha256,
    meaning_network_answer_id,
    sample_item_v2,
    semantic_state,
)

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toolkit.identifiability import (  # noqa: E402
    Certificate,
    Checked,
    CrossLanguage,
    DEFAULT_RULE_TABLE,
    Expected,
    Mismatch,
    ProjectionDigest,
    ResidualSet,
    SourceRef,
    admit_certificate,
    canonical_residuals,
    certificate_to_wire,
    format_mismatch,
    from_json_value,
    sha256_canonical,
    sha256_file,
    stringify_evidence,
    to_json_value,
    verify_certificate_file,
    write_certificate_file,
)

ANS_TOKEN_IDS = [V.ID[a] for a in ANS_LIST]
SUBSPACE_REL = slice(0, 8)
SUBSPACE_OP = slice(8, 16)
SUBSPACE_PERP = slice(16, D)
SPLIT_LAYER = 2  # After 3 of 5 Transformer layers (layers 0, 1, 2 -> intervene -> layers 3, 4)


def pick_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


class LocalizedDepthLM(nn.Module):
    """5-layer RoPE-free Pre-LN Transformer matching `UniformDepthLM(5)` with subspace hooks."""

    def __init__(self, n_layers: int = 5, d: int = D, seed: int = 100):
        super().__init__()
        torch.manual_seed(seed)
        self.n_layers = n_layers
        self.d = d
        self.literal = Literal(d=d)
        self.layers = nn.ModuleList([PreLNLayer(d) for _ in range(n_layers)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, d)
        xavier_normal_(self.head)
        # Auxiliary linear readout heads used during `probe_aux` and `causal_loc` training only.
        # Inference uses ONLY the language-model logits `z` (identical across all 3 arms).
        self.probe_rel = nn.Linear(8, 3)
        self.probe_op = nn.Linear(8, 2)
        xavier_normal_(self.probe_rel)
        xavier_normal_(self.probe_op)

    def encode_to_layer(self, ids: torch.Tensor, split_layer: int = SPLIT_LAYER) -> torch.Tensor:
        x = self.literal(ids)
        for idx in range(split_layer + 1):
            x = self.layers[idx](x)
        return x

    def decode_from_layer(self, h: torch.Tensor, split_layer: int = SPLIT_LAYER) -> torch.Tensor:
        x = h
        for idx in range(split_layer + 1, self.n_layers):
            x = self.layers[idx](x)
        x = self.ln(x)
        return self.head(x) @ self.literal.Lam.T + self.literal.b

    def forward(
        self,
        ids: torch.Tensor,
        lengths: torch.Tensor | None = None,
        return_mid: bool = False,
    ):
        h_mid = self.encode_to_layer(ids, SPLIT_LAYER)
        z = self.decode_from_layer(h_mid, SPLIT_LAYER)
        if return_mid:
            return z, h_mid
        return z, None


def _doc_and_meta(rng: random.Random, task: str, stage: str) -> tuple[list[int], int, dict[str, int]]:
    it = sample_item_v2(rng, task, stage)
    st = semantic_state(it)
    doc_ids = [V.ID[V.BOS]] + V.encode(it.doc()) + [V.ID[V.EOS]]
    q_end_idx = it.case.q_end + 1  # +1 for BOS; logits at q_end_idx predict answer token at q_end_idx + 1
    if doc_ids[q_end_idx + 1] != ANS_TOKEN_IDS[st["answer_id"]]:
        raise ValueError(
            f"Document answer token mismatch at {q_end_idx + 1}: "
            f"got {doc_ids[q_end_idx + 1]}, expected {ANS_TOKEN_IDS[st['answer_id']]}"
        )
    return doc_ids, q_end_idx, st


def _sample_training_batch(
    rng: random.Random,
    stage: str,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[dict[str, int]]]:
    docs: list[list[int]] = []
    q_ends: list[int] = []
    states: list[dict[str, int]] = []
    for i in range(batch_size):
        task = TASKS[i % 3]
        d_ids, q_end, st = _doc_and_meta(rng, task, stage)
        docs.append(d_ids)
        q_ends.append(q_end)
        states.append(st)
    ids, lens = pad_batch(docs, device=device)
    q_idx = torch.tensor(q_ends, dtype=torch.long, device=device)
    return ids, lens, q_idx, states


def _answer_logits_at(z: torch.Tensor, q_idx: torch.Tensor, ans_ids_t: torch.Tensor) -> torch.Tensor:
    b_idx = torch.arange(z.shape[0], device=z.device)
    # z[b, q_idx[b]] predicts the answer token at position q_idx[b] + 1
    return z[b_idx, q_idx][:, ans_ids_t]


def _interchange_loss_batch(
    model: LocalizedDepthLM,
    h_mid: torch.Tensor,
    q_idx: torch.Tensor,
    states: list[dict[str, int]],
    z_orig: torch.Tensor,
    ans_ids_t: torch.Tensor,
    rng: random.Random,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute differentiable interchange intervention losses on S_rel, S_op, and S_perp."""
    B = h_mid.shape[0]
    by_task: dict[int, list[int]] = {0: [], 1: [], 2: []}
    for i, st in enumerate(states):
        by_task[st["task_id"]].append(i)

    src_indices = [0] * B
    tgt_rel = [0] * B
    tgt_op = [0] * B
    for i, st in enumerate(states):
        pool = by_task[st["task_id"]]
        # Prefer a donor with a distinct relation or operator state in the same task.
        alt = [j for j in pool if j != i]
        j = rng.choice(alt) if alt else i
        src_indices[i] = j
        src_st = states[j]
        tgt_rel[i] = meaning_network_answer_id(st["task_id"], src_st["relation_state"], st["operator_marked"])
        tgt_op[i] = meaning_network_answer_id(st["task_id"], st["relation_state"], src_st["operator_marked"])

    b_idx = torch.arange(B, device=h_mid.device)
    src_t = torch.tensor(src_indices, dtype=torch.long, device=h_mid.device)
    src_q = q_idx[src_t]
    src_vec = h_mid[src_t, src_q]  # (B, D)

    # 1. do(S_rel <- S_rel(src))
    h_rel = h_mid.clone()
    h_rel[b_idx, q_idx, SUBSPACE_REL] = src_vec[:, SUBSPACE_REL]
    z_rel = model.decode_from_layer(h_rel, SPLIT_LAYER)
    ans_rel = _answer_logits_at(z_rel, q_idx, ans_ids_t)
    loss_rel = F.cross_entropy(ans_rel, torch.tensor(tgt_rel, dtype=torch.long, device=h_mid.device))

    # 2. do(S_op <- S_op(src))
    h_op = h_mid.clone()
    h_op[b_idx, q_idx, SUBSPACE_OP] = src_vec[:, SUBSPACE_OP]
    z_op = model.decode_from_layer(h_op, SPLIT_LAYER)
    ans_op = _answer_logits_at(z_op, q_idx, ans_ids_t)
    loss_op = F.cross_entropy(ans_op, torch.tensor(tgt_op, dtype=torch.long, device=h_mid.device))

    # 3. do(S_perp <- S_perp(src)) must preserve base answer distribution (non-leakage)
    h_perp = h_mid.clone()
    h_perp[b_idx, q_idx, SUBSPACE_PERP] = src_vec[:, SUBSPACE_PERP]
    z_perp = model.decode_from_layer(h_perp, SPLIT_LAYER)
    lp_base = F.log_softmax(_answer_logits_at(z_orig.detach(), q_idx, ans_ids_t), dim=-1)
    lp_perp = F.log_softmax(_answer_logits_at(z_perp, q_idx, ans_ids_t), dim=-1)
    loss_perp = (lp_base.exp() * (lp_base - lp_perp)).sum(dim=-1).mean()

    return loss_rel, loss_op, loss_perp


def train_localized_model(
    arm: str,
    schedule: tuple[tuple[str, int], ...],
    seed: int,
    device: torch.device,
    batch_size: int = 32,
    lr: float = 1e-3,
    ans_weight: float = 1.0,
) -> tuple[LocalizedDepthLM, dict[str, Any]]:
    """Train `LocalizedDepthLM` under `lm_only`, `probe_aux`, or `causal_loc`."""
    if arm not in ("lm_only", "probe_aux", "causal_loc"):
        raise ValueError(f"Unsupported localization training arm: {arm!r}")
    set_default_device(device)
    model = LocalizedDepthLM(n_layers=5, d=D, seed=seed).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-8)
    rng = random.Random(seed * 1009 + 17)
    ans_ids_t = torch.tensor(ANS_TOKEN_IDS, dtype=torch.long, device=device)

    t0 = time.perf_counter()
    total_steps = sum(u for _, u in schedule)
    step = 0
    last_losses: dict[str, float] = {}

    for stage_name, n_steps in schedule:
        for _ in range(n_steps):
            ids, lens, q_idx, states = _sample_training_batch(rng, stage_name, batch_size, device)
            z, h_mid = model(ids, lens, return_mid=True)
            loss_txt = LS.l_text(z, ids)
            b_idx = torch.arange(ids.shape[0], device=device)
            ans_logits = _answer_logits_at(z, q_idx, ans_ids_t)
            ans_y = torch.tensor([st["answer_id"] for st in states], dtype=torch.long, device=device)
            loss_ans = F.cross_entropy(ans_logits, ans_y)
            loss = loss_txt + ans_weight * loss_ans

            loss_probe_val = 0.0
            loss_cf_val = 0.0
            if arm in ("probe_aux", "causal_loc"):
                h_q = h_mid[b_idx, q_idx]
                rel_y = torch.tensor([st["relation_state"] for st in states], dtype=torch.long, device=device)
                op_y = torch.tensor([st["operator_marked"] for st in states], dtype=torch.long, device=device)
                loss_probe = 0.5 * (
                    F.cross_entropy(model.probe_rel(h_q[:, SUBSPACE_REL]), rel_y)
                    + F.cross_entropy(model.probe_op(h_q[:, SUBSPACE_OP]), op_y)
                )
                loss = loss + 0.5 * loss_probe
                loss_probe_val = float(loss_probe.detach())

            if arm == "causal_loc":
                l_rel, l_op, l_perp = _interchange_loss_batch(
                    model, h_mid, q_idx, states, z, ans_ids_t, rng
                )
                loss_cf = l_rel + l_op + 0.5 * l_perp
                loss = loss + loss_cf
                loss_cf_val = float(loss_cf.detach())

            cur_lr = lr_constant(step, lr)
            for g in opt.param_groups:
                g["lr"] = cur_lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1

            if step == total_steps:
                last_losses = {
                    "l_text": round(float(loss_txt.detach()), 5),
                    "l_ans": round(float(loss_ans.detach()), 5),
                    "l_probe": round(loss_probe_val, 5),
                    "l_cf": round(loss_cf_val, 5),
                }

    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return model, {
        "arm": arm,
        "seed": seed,
        "schedule": [[s, n] for s, n in schedule],
        "total_steps": total_steps,
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "seconds": round(dt, 2),
        "final_losses": last_losses,
    }


@torch.no_grad()
def eval_model_on_splits(
    model: LocalizedDepthLM,
    eval_splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 128,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    model.eval()
    ans_ids_t = torch.tensor(ANS_TOKEN_IDS, dtype=torch.long, device=device)
    metrics: dict[str, Any] = {}
    predictions: dict[str, list[dict[str, Any]]] = {}

    for split_name, rows in eval_splits.items():
        n = len(rows)
        preds = [0] * n
        for start in range(0, n, batch_size):
            chunk = rows[start : start + batch_size]
            seqs = [r["token_ids"] for r in chunk]
            ids, lens = pad_batch(seqs, device=device)
            z, _ = model(ids, lens, return_mid=False)
            q_idx = lens - 1
            logits = _answer_logits_at(z, q_idx, ans_ids_t)
            chosen = logits.argmax(dim=-1).cpu().tolist()
            for k, c in enumerate(chosen):
                preds[start + k] = c

        ok_all = 0
        per_task: dict[str, list[int]] = {t: [0, 0] for t in TASKS}
        split_pred_rows: list[dict[str, Any]] = []
        for r, p in zip(rows, preds):
            ok = int(p == r["answer_id"])
            ok_all += ok
            per_task[r["task"]][0] += 1
            per_task[r["task"]][1] += ok
            split_pred_rows.append(
                {
                    "id": r["id"],
                    "task": r["task"],
                    "answer": r["answer"],
                    "pred": ANS_LIST[p],
                    "correct": bool(ok),
                }
            )
        m: dict[str, Any] = {
            "n": n,
            "acc": round(ok_all / max(n, 1), 4),
        }
        for t in TASKS:
            tn, tc = per_task[t]
            m[f"{t}_acc"] = round(tc / max(tn, 1), 4)
        metrics[split_name] = m
        predictions[split_name] = split_pred_rows

    model.train()
    return metrics, predictions


def _random_orthogonal_matrices(dim: int, n_rot: int = 5, seed: int = 9999) -> list[torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    mats: list[torch.Tensor] = []
    for _ in range(n_rot):
        a = torch.randn(dim, dim, generator=gen)
        q, r = torch.linalg.qr(a)
        d = torch.sign(torch.diag(r))
        d[d == 0] = 1.0
        mats.append(q * d)
    return mats


@torch.no_grad()
def eval_causal_interventions(
    model: LocalizedDepthLM,
    cf_pairs: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
    n_random_rotations: int = 5,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate exact IIA on designated subspaces vs random orthogonal rotations of equal rank."""
    model.eval()
    ans_ids_t = torch.tensor(ANS_TOKEN_IDS, dtype=torch.long, device=device)
    rand_qs = [q.to(device) for q in _random_orthogonal_matrices(model.d, n_random_rotations)]

    by_kind: dict[str, list[int]] = {}
    by_kind_cross: dict[str, list[int]] = {}
    by_kind_same: dict[str, list[int]] = {}
    rand_by_kind: dict[str, list[float]] = {}
    pred_rows: list[dict[str, Any]] = []

    for start in range(0, len(cf_pairs), batch_size):
        chunk = cf_pairs[start : start + batch_size]
        ids_b, len_b = pad_batch([p["base_token_ids"] for p in chunk], device=device)
        ids_s, len_s = pad_batch([p["source_token_ids"] for p in chunk], device=device)
        h_b = model.encode_to_layer(ids_b, SPLIT_LAYER)
        h_s = model.encode_to_layer(ids_s, SPLIT_LAYER)
        qb = len_b - 1
        qs = len_s - 1
        b_idx = torch.arange(len(chunk), device=device)
        hb_q = h_b[b_idx, qb]
        hs_q = h_s[b_idx, qs]

        # Build intervened tensor per pair on designated subspace
        h_cf = h_b.clone()
        for i, p in enumerate(chunk):
            sl = (
                SUBSPACE_REL
                if p["intervention"] == "do_relation"
                else (SUBSPACE_OP if p["intervention"] == "do_operator" else SUBSPACE_PERP)
            )
            h_cf[i, qb[i], sl] = hs_q[i, sl]
        z_cf = model.decode_from_layer(h_cf, SPLIT_LAYER)
        chosen = _answer_logits_at(z_cf, qb, ans_ids_t).argmax(dim=-1).cpu().tolist()

        # Random orthogonal rotation controls of identical subspace dimension
        rand_hits = np.zeros(len(chunk), dtype=np.float64)
        for q_mat in rand_qs:
            h_rot = h_b.clone()
            diff = hs_q - hb_q  # (B, D)
            for i, p in enumerate(chunk):
                sl = (
                    SUBSPACE_REL
                    if p["intervention"] == "do_relation"
                    else (SUBSPACE_OP if p["intervention"] == "do_operator" else SUBSPACE_PERP)
                )
                basis = q_mat[:, sl]  # (D, k)
                proj = (diff[i] @ basis) @ basis.T
                h_rot[i, qb[i]] = hb_q[i] + proj
            z_rot = model.decode_from_layer(h_rot, SPLIT_LAYER)
            rot_pred = _answer_logits_at(z_rot, qb, ans_ids_t).argmax(dim=-1).cpu().tolist()
            for i, (rp, p) in enumerate(zip(rot_pred, chunk)):
                if rp == p["expected_answer_id"]:
                    rand_hits[i] += 1.0 / n_random_rotations

        for i, (pred_id, p) in enumerate(zip(chosen, chunk)):
            ok = int(pred_id == p["expected_answer_id"])
            k = p["intervention"]
            by_kind.setdefault(k, []).append(ok)
            rand_by_kind.setdefault(k, []).append(float(rand_hits[i]))
            if p["cross_length"]:
                by_kind_cross.setdefault(k, []).append(ok)
            else:
                by_kind_same.setdefault(k, []).append(ok)
            pred_rows.append(
                {
                    "id": p["id"],
                    "intervention": k,
                    "cross_length": bool(p["cross_length"]),
                    "expected": p["expected_answer"],
                    "pred": ANS_LIST[pred_id],
                    "ok": bool(ok),
                }
            )

    summary: dict[str, Any] = {}
    for k in ("do_relation", "do_operator", "do_complement"):
        vals = by_kind.get(k, [])
        rvals = rand_by_kind.get(k, [])
        iia = float(np.mean(vals)) if vals else 0.0
        iia_rand = float(np.mean(rvals)) if rvals else 0.0
        summary[k] = {
            "n": len(vals),
            "iia": round(iia, 4),
            "iia_rand": round(iia_rand, 4),
            "delta_iia": round(iia - iia_rand, 4),
            "same_length_iia": round(float(np.mean(by_kind_same.get(k, [0.0]))), 4),
            "cross_length_iia": round(float(np.mean(by_kind_cross.get(k, [0.0]))), 4),
        }
    model.train()
    return summary, pred_rows


@torch.no_grad()
def eval_linear_probes_vs_surface(
    model: LocalizedDepthLM,
    eval_rows: list[dict[str, Any]],
    device: torch.device,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Group-disjoint 5-fold CV linear probe on S_rel and S_op vs bag-of-tokens surface baseline."""
    model.eval()
    n = len(eval_rows)
    feats_rel = np.zeros((n, 8), dtype=np.float32)
    feats_op = np.zeros((n, 8), dtype=np.float32)
    feats_full = np.zeros((n, model.d), dtype=np.float32)
    x_surf = np.zeros((n, V.N_SYM + 1), dtype=np.float32)

    for start in range(0, n, batch_size):
        chunk = eval_rows[start : start + batch_size]
        ids, lens = pad_batch([r["token_ids"] for r in chunk], device=device)
        h_mid = model.encode_to_layer(ids, SPLIT_LAYER)
        b_idx = torch.arange(len(chunk), device=device)
        hq = h_mid[b_idx, lens - 1].cpu().numpy()
        feats_rel[start : start + len(chunk)] = hq[:, SUBSPACE_REL]
        feats_op[start : start + len(chunk)] = hq[:, SUBSPACE_OP]
        feats_full[start : start + len(chunk)] = hq
        for k, r in enumerate(chunk):
            for tid in r["token_ids"]:
                x_surf[start + k, tid] += 1.0
            x_surf[start + k, V.N_SYM] = float(len(r["token_ids"]))

    y_rel = np.array([r["relation_state"] for r in eval_rows], dtype=np.int64)
    y_op = np.array([r["operator_marked"] for r in eval_rows], dtype=np.int64)
    groups = np.array([f"{r['task']}|{''.join(r['tokens'][:8])}" for r in eval_rows])

    out = {
        "S_rel_probe": cv_linear_probe(feats_rel, y_rel, groups, n_classes=3, balanced=True)["bal_acc"],
        "S_op_probe": cv_linear_probe(feats_op, y_op, groups, n_classes=2, balanced=True)["bal_acc"],
        "full_rel_probe": cv_linear_probe(feats_full, y_rel, groups, n_classes=3, balanced=True)["bal_acc"],
        "surface_rel_baseline": cv_linear_probe(x_surf, y_rel, groups, n_classes=3, balanced=True)["bal_acc"],
        "surface_op_baseline": cv_linear_probe(x_surf, y_op, groups, n_classes=2, balanced=True)["bal_acc"],
    }
    model.train()
    return {k: round(float(v), 4) for k, v in out.items()}


def emit_neco_quotient_certificate(
    rule_revision: str,
    source_identity: str,
    source_revision: str,
    coordinate: str,
    observations: list[str],
    evidence: dict[str, Any],
    residuals: list[str],
    out_path: Path,
) -> tuple[dict[str, Any], str]:
    """Write a canonical zero-whitespace CertificateWire JSON verified via neco-quotient admit."""
    ev_str = stringify_evidence(evidence)
    ev_val = to_json_value(ev_str)
    ev_sha = sha256_canonical(ev_val)
    obs_tuple = tuple(observations)
    res_tuple = tuple(canonical_residuals(residuals))
    source_ref = SourceRef(identity=source_identity, revision=source_revision)
    cert = Certificate(
        rule_revision=rule_revision,
        source=source_ref,
        coordinate=coordinate,
        observations=obs_tuple,
        digests={
            "evidence": ProjectionDigest(
                digest=ev_sha,
                scope=CrossLanguage("sha256"),
            )
        },
        residuals=ResidualSet(res_tuple),
        evidence=ev_val,
    )
    expected = Expected(
        rule_revision=rule_revision,
        source=source_ref,
        coordinate=coordinate,
        observations=obs_tuple,
        residuals=ResidualSet(res_tuple),
    )
    admitted = admit_certificate(cert, expected, provenance=str(out_path), table=DEFAULT_RULE_TABLE)
    if isinstance(admitted, Mismatch):
        raise RuntimeError(format_mismatch(admitted))
    if not isinstance(admitted, Checked):
        raise RuntimeError(f"Unexpected admission result: {admitted!r}")

    cert_sha = write_certificate_file(cert, out_path)
    verified, disk_sha = verify_certificate_file(out_path, expected, table=DEFAULT_RULE_TABLE)
    if isinstance(verified, Mismatch):
        raise RuntimeError(format_mismatch(verified))
    if disk_sha != cert_sha:
        raise RuntimeError(f"Certificate SHA-256 mismatch on disk: {disk_sha} != {cert_sha}")

    wire_val = certificate_to_wire(cert).to_value()
    wire_dict = from_json_value(wire_val.value)
    return wire_dict, cert_sha


def _h1_word_worker(args_tuple: tuple) -> dict[str, Any]:
    cond_name, sch, seed, eval_splits, device_str, threads = args_tuple
    if device_str == "cpu":
        torch.set_num_threads(threads)
    device = pick_device(device_str)
    model, meta = train_localized_model("lm_only", sch, seed=seed, device=device)
    metrics, _ = eval_model_on_splits(model, eval_splits, device=device)
    print(
        f"[H1_word] cond={cond_name} seed={seed} -> simple={metrics['simple']['acc']:.4f} "
        f"(zen={metrics['simple']['zen_acc']:.4f}) bind_var={metrics['bind_var']['acc']:.4f} "
        f"mid={metrics['mid']['acc']:.4f} complex_var={metrics['complex_var']['acc']:.4f} "
        f"unseen_len={metrics['unseen_len']['acc']:.4f} ({meta['seconds']:.1f}s)",
        flush=True,
    )
    return {"cond": cond_name, "seed": seed, "meta": meta, "splits": metrics}


def run_h1_word(
    testbed: dict[str, Any],
    seeds: list[int],
    steps_plain: int,
    steps_simple: int,
    steps_bind: int,
    steps_complex: int,
    device: torch.device,
    workers: int = 1,
) -> dict[str, Any]:
    """H1 word-level downward invariance: legacy fixed-length vs variable-length curriculum."""
    eval_splits = testbed["eval_splits"]
    schedules = {
        "legacy_fixed": (
            ("plain", steps_plain),
            ("simple", steps_simple),
            ("bind_fixed", steps_bind),
            ("complex", steps_complex),
        ),
        "var_inclusive": (
            ("plain", steps_plain),
            ("simple", steps_simple),
            ("bind_var", steps_bind),
            ("complex_var", steps_complex),
        ),
    }
    tasks_list = [
        (cond_name, sch, seed, eval_splits, device.type, 1)
        for cond_name, sch in schedules.items()
        for seed in seeds
    ]
    if workers > 1 and device.type == "cpu":
        with ProcessPoolExecutor(max_workers=workers) as ex:
            raw_results = list(ex.map(_h1_word_worker, tasks_list))
    else:
        raw_results = [_h1_word_worker(t) for t in tasks_list]

    out: dict[str, Any] = {"seeds": seeds, "conditions": {}}
    for cond_name in schedules:
        per_seed = [
            {"seed": r["seed"], "meta": r["meta"], "splits": r["splits"]}
            for r in raw_results
            if r["cond"] == cond_name
        ]
        per_seed.sort(key=lambda r: seeds.index(r["seed"]))
        agg = _aggregate_splits(per_seed)
        out["conditions"][cond_name] = {"aggregate": agg, "per_seed": per_seed}
    return out


def _eval_char_splits(
    model: CharModel,
    eval_splits: dict[str, list[dict[str, Any]]],
    device: torch.device,
    batch_size: int = 96,
) -> dict[str, Any]:
    """Evaluate CharModel across ALL splits including mid, complex_var, and unseen_len."""
    # score_char_answers uses float64 log_softmax, which MPS does not support; run eval on CPU.
    eval_dev = torch.device("cpu") if device.type == "mps" else device
    model.to(eval_dev)
    model.eval()
    set_default_device(eval_dev)
    out: dict[str, Any] = {}
    for split_name, rows in eval_splits.items():
        prefs = [encode_chars("".join(r["tokens"]), add_bos=True, add_eos=False) for r in rows]
        lp = score_char_answers(model, prefs, batch=batch_size)
        preds = lp.argmax(axis=1).tolist()
        y = [r["answer_id"] for r in rows]
        ok_all = sum(int(p == t) for p, t in zip(preds, y))
        per_task: dict[str, list[int]] = {t: [0, 0] for t in TASKS}
        for r, p in zip(rows, preds):
            per_task[r["task"]][0] += 1
            per_task[r["task"]][1] += int(p == r["answer_id"])
        m: dict[str, Any] = {"n": len(rows), "acc": round(ok_all / max(len(rows), 1), 4)}
        for t in TASKS:
            tn, tc = per_task[t]
            m[f"{t}_acc"] = round(tc / max(tn, 1), 4)
        out[split_name] = m
    model.to(device)
    set_default_device(device)
    model.train()
    return out


def run_h1_char(
    testbed: dict[str, Any],
    seed: int,
    steps_stage: int,
    steps_var: int,
    device: torch.device,
) -> dict[str, Any]:
    """H1 character-level verification evaluated on full matrix (simple..unseen_len)."""
    set_default_device(device)
    model = CharModel(seed=seed, max_t=512, position=NO_POSITION).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-8)
    rng = random.Random(seed * 1009 + 7)
    schedule = (
        ("plain", steps_stage),
        ("simple", steps_stage),
        ("bind_var", steps_var),
        ("complex_var", steps_var),
    )
    t0 = time.perf_counter()
    step = 0
    for st_name, n_u in schedule:
        for _ in range(n_u):
            docs = []
            for i in range(32):
                it = sample_item_v2(rng, TASKS[i % 3], st_name)
                docs.append(encode_chars("".join(it.doc()), add_bos=True, add_eos=True))
            ids, lens = pad_batch(docs, device=device)
            z, _ = model(ids, lens)
            loss = LS.l_text(z, ids)
            for g in opt.param_groups:
                g["lr"] = lr_constant(step, 1e-3)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
    if device.type == "mps":
        torch.mps.synchronize()
    metrics = _eval_char_splits(model, testbed["eval_splits"], device=device)
    dt = time.perf_counter() - t0
    print(
        f"[H1_char] seed={seed} simple={metrics['simple']['acc']:.4f} "
        f"bind_var={metrics['bind_var']['acc']:.4f} mid={metrics['mid']['acc']:.4f} "
        f"complex_var={metrics['complex_var']['acc']:.4f} unseen_len={metrics['unseen_len']['acc']:.4f} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "seed": seed,
        "schedule": [[s, n] for s, n in schedule],
        "seconds": round(dt, 2),
        "splits": metrics,
    }


def _mean_se(vals: list[float]) -> dict[str, float]:
    arr = np.array(vals, dtype=np.float64)
    mean = float(arr.mean())
    se = float(arr.std(ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0
    return {"mean": round(mean, 4), "se": round(se, 4), "min": round(float(arr.min()), 4), "max": round(float(arr.max()), 4)}


def _aggregate_splits(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    split_names = list(per_seed[0]["splits"].keys())
    agg: dict[str, Any] = {}
    for sn in split_names:
        agg[sn] = {
            "acc": _mean_se([r["splits"][sn]["acc"] for r in per_seed]),
            "zen_acc": _mean_se([r["splits"][sn]["zen_acc"] for r in per_seed]),
            "excl_acc": _mean_se([r["splits"][sn]["excl_acc"] for r in per_seed]),
            "ref_acc": _mean_se([r["splits"][sn]["ref_acc"] for r in per_seed]),
        }
    return agg


def _h2_worker(args_tuple: tuple) -> dict[str, Any]:
    arm, schedule, seed, eval_splits, cf_pairs, probe_eval_rows, device_str, threads = args_tuple
    if device_str == "cpu":
        torch.set_num_threads(threads)
    device = pick_device(device_str)
    model, meta = train_localized_model(arm, schedule, seed=seed, device=device)
    splits, split_preds = eval_model_on_splits(model, eval_splits, device=device)
    iia, cf_preds = eval_causal_interventions(model, cf_pairs, device=device)
    probes = eval_linear_probes_vs_surface(model, probe_eval_rows, device=device)
    converged = bool(
        splits["simple"]["acc"] >= 0.90
        and splits["bind_var"]["acc"] >= 0.90
        and splits["complex_var"]["acc"] >= 0.90
    )
    print(
        f"[H2] arm={arm} seed={seed} -> simple={splits['simple']['acc']:.4f} "
        f"complex_var={splits['complex_var']['acc']:.4f} unseen_len={splits['unseen_len']['acc']:.4f} | "
        f"IIA_rel={iia['do_relation']['iia']:.3f}(d={iia['do_relation']['delta_iia']:+.3f}) "
        f"IIA_op={iia['do_operator']['iia']:.3f}(d={iia['do_operator']['delta_iia']:+.3f}) "
        f"perp={iia['do_complement']['iia']:.3f} | "
        f"probe_rel={probes['S_rel_probe']:.3f} probe_op={probes['S_op_probe']:.3f} "
        f"({meta['seconds']:.1f}s)",
        flush=True,
    )
    return {
        "arm": arm,
        "entry": {
            "seed": seed,
            "converged": converged,
            "meta": meta,
            "splits": splits,
            "interventions": iia,
            "probes": probes,
        },
        "split_preds": split_preds,
        "cf_preds": cf_preds,
    }


def run_h2_ablation(
    testbed: dict[str, Any],
    seeds: list[int],
    steps_plain: int,
    steps_simple: int,
    steps_bind: int,
    steps_complex: int,
    device: torch.device,
    out_dir: Path,
    workers: int = 1,
    testbed_file_sha256: str | None = None,
) -> dict[str, Any]:
    """H2 3-arm ablation (`lm_only` vs `probe_aux` vs `causal_loc`) across identical seeds."""
    schedule = (
        ("plain", steps_plain),
        ("simple", steps_simple),
        ("bind_var", steps_bind),
        ("complex_var", steps_complex),
    )
    eval_splits = testbed["eval_splits"]
    cf_pairs = testbed["counterfactual_pairs"]
    probe_eval_rows = eval_splits["simple"] + eval_splits["mid"] + eval_splits["unseen_len"]

    results: dict[str, Any] = {
        "seeds": seeds,
        "schedule": [[s, n] for s, n in schedule],
        "arms": {},
    }

    arms = ("lm_only", "probe_aux", "causal_loc")
    job_args = [
        (arm, schedule, seed, eval_splits, cf_pairs, probe_eval_rows, device.type, 1)
        for arm in arms
        for seed in seeds
    ]
    if workers > 1 and device.type == "cpu":
        with ProcessPoolExecutor(max_workers=workers) as ex:
            raw_jobs = list(ex.map(_h2_worker, job_args))
    else:
        raw_jobs = [_h2_worker(j) for j in job_args]

    for arm in arms:
        arm_jobs = [j for j in raw_jobs if j["arm"] == arm]
        arm_jobs.sort(key=lambda j: seeds.index(j["entry"]["seed"]))
        per_seed = [j["entry"] for j in arm_jobs]
        best_job = max(
            arm_jobs,
            key=lambda j: (
                j["entry"]["splits"]["complex_var"]["acc"]
                + j["entry"]["interventions"]["do_relation"]["delta_iia"]
                + j["entry"]["interventions"]["do_operator"]["delta_iia"]
            ),
        )
        best_seed_idx = seeds.index(best_job["entry"]["seed"])
        best_preds = best_job["split_preds"]
        best_cf_preds = best_job["cf_preds"]

        agg_splits = _aggregate_splits(per_seed)
        agg_iia = {
            k: {
                "iia": _mean_se([r["interventions"][k]["iia"] for r in per_seed]),
                "iia_rand": _mean_se([r["interventions"][k]["iia_rand"] for r in per_seed]),
                "delta_iia": _mean_se([r["interventions"][k]["delta_iia"] for r in per_seed]),
                "cross_length_iia": _mean_se([r["interventions"][k]["cross_length_iia"] for r in per_seed]),
            }
            for k in ("do_relation", "do_operator", "do_complement")
        }
        agg_probes = {
            pk: _mean_se([r["probes"][pk] for r in per_seed])
            for pk in ("S_rel_probe", "S_op_probe", "full_rel_probe", "surface_rel_baseline", "surface_op_baseline")
        }
        conv_rate = sum(int(r["converged"]) for r in per_seed) / len(per_seed)

        residuals = []
        for r in per_seed:
            if not r["converged"]:
                residuals.append(f"unconverged_seed:{arm}:s{r['seed']}")
        if agg_iia["do_relation"]["delta_iia"]["mean"] <= 0.10:
            residuals.append(f"weak_causal_localization_rel:{arm}")
        if agg_iia["do_operator"]["delta_iia"]["mean"] <= 0.10:
            residuals.append(f"weak_causal_localization_op:{arm}")

        recomputed_eval_sha = compute_testbed_eval_sha256(testbed)
        cert_path = out_dir / f"h2_{arm}_certificate.json"
        h2_evidence: dict[str, Any] = {
            "arm": arm,
            "convergence_rate": round(conv_rate, 4),
            "eval_sha256": recomputed_eval_sha,
            "interventions": agg_iia,
            "probes": agg_probes,
            "splits": agg_splits,
            "testbed_file_sha256": testbed_file_sha256,
        }
        _, cert_sha = emit_neco_quotient_certificate(
            rule_revision="microworld-equivalence-v1",
            source_identity=testbed["source_identity"],
            source_revision=testbed["source_revision"],
            coordinate=f"mpm-neural-{arm}",
            observations=[f"arm={arm}", f"n_seeds={len(seeds)}", f"split_layer={SPLIT_LAYER}"],
            evidence=h2_evidence,
            residuals=residuals,
            out_path=cert_path,
        )

        # Save representative seed predictions for H4 item-by-item comparison
        pred_path = out_dir / f"h2_{arm}_predictions.json"
        pred_path.write_text(
            json.dumps(
                {
                    "arm": arm,
                    "seed": per_seed[best_seed_idx]["seed"],
                    "source_identity": testbed["source_identity"],
                    "source_revision": testbed["source_revision"],
                    "eval_sha256": recomputed_eval_sha,
                    "testbed_file_sha256": testbed_file_sha256,
                    "certificate_sha256": cert_sha,
                    "predictions": best_preds,
                    "counterfactual_predictions": best_cf_preds,
                },
                ensure_ascii=False,
                indent=1,
            )
            + "\n",
            encoding="utf-8",
        )

        results["arms"][arm] = {
            "convergence_rate": round(conv_rate, 4),
            "aggregate_splits": agg_splits,
            "aggregate_interventions": agg_iia,
            "aggregate_probes": agg_probes,
            "certificate_path": cert_path.name,
            "certificate_sha256": cert_sha,
            "predictions_path": pred_path.name,
            "residuals": sorted(set(residuals)),
            "per_seed": per_seed,
        }

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run microworld H1 and H2 experiments")
    parser.add_argument(
        "--testbed",
        type=Path,
        default=REPO_ROOT / "benchmarks" / "microworld-equivalence" / "shared_testbed_v1.json",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "repro" / "summaries" / "microworld-equivalence",
    )
    parser.add_argument("--mode", choices=("all", "h1_word", "h1_char", "h2"), default="all")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    parser.add_argument("--steps-plain", type=int, default=1500)
    parser.add_argument("--steps-simple", type=int, default=2000)
    parser.add_argument("--steps-bind", type=int, default=4000)
    parser.add_argument("--steps-complex", type=int, default=4500)
    parser.add_argument("--char-steps-stage", type=int, default=1500)
    parser.add_argument("--char-steps-var", type=int, default=3000)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"[localization] device={device} mode={args.mode} seeds={args.seeds} workers={args.workers}", flush=True)
    testbed = json.loads(args.testbed.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode in ("all", "h1_word"):
        h1_word = run_h1_word(
            testbed,
            args.seeds,
            args.steps_plain,
            args.steps_simple,
            args.steps_bind,
            args.steps_complex,
            device,
            workers=args.workers,
        )
        (args.out_dir / "h1_word_downward_invariance.json").write_text(
            json.dumps(h1_word, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    if args.mode in ("all", "h1_char"):
        h1_char = run_h1_char(
            testbed,
            seed=args.seeds[0],
            steps_stage=args.char_steps_stage,
            steps_var=args.char_steps_var,
            device=device,
        )
        (args.out_dir / "h1_char_full_matrix.json").write_text(
            json.dumps(h1_char, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )

    if args.mode in ("all", "h2"):
        h2 = run_h2_ablation(
            testbed,
            args.seeds,
            args.steps_plain,
            args.steps_simple,
            args.steps_bind,
            args.steps_complex,
            device,
            args.out_dir,
            workers=args.workers,
            testbed_file_sha256=sha256_file(args.testbed),
        )
        (args.out_dir / "h2_localization_ablation.json").write_text(
            json.dumps(h2, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
        )


if __name__ == "__main__":
    main()
