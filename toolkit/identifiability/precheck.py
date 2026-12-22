"""Mechanical pre-run gates: rule identifiability, matched conditions, and seed power."""
from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from statistics import NormalDist
from typing import Any

from .certificate import (
    Certificate,
    Checked,
    CrossLanguage,
    DEFAULT_RULE_TABLE,
    DomainCertificate,
    DomainExpected,
    Expected,
    Mismatch,
    Ok,
    ProjectionDigest,
    RULE_PRECHECK_V2,
    ResidualSet,
    SourceRef,
    bind_source_revision,
    canonical_residuals,
    decode_canonical,
    decode_certificate_bytes,
    encode_certificate_bytes,
    format_mismatch,
    from_json_value,
    sha256_canonical,
    sha256_file,
    stringify_evidence,
    to_json_value,
    verify_certificate_file,
)

STATUS_CONFIRMED = "確定"
STATUS_RESIDUAL = "残余"
STATUS_STOPPED = "停止"
STATUS_FAILED = "失敗"

_ROLE_JA_TO_ENG: dict[str, str] = {
    "美香": "mika",
    "遥": "haruka",
    "凛": "rin",
    "奈緒": "nao",
    "結衣": "yui",
    "蓮": "ren",
    "空": "sora",
    "慧": "kei",
}

_ENTITY_SPELLINGS: dict[str, tuple[str, ...]] = {
    "mika": ("mika", "美香"),
    "haruka": ("haruka", "遥"),
    "rin": ("rin", "凛"),
    "nao": ("nao", "奈緒", "奈绪"),
    "yui": ("yui", "結衣", "结衣"),
    "ren": ("ren", "蓮", "莲"),
    "sora": ("sora", "空"),
    "kei": ("kei", "慧"),
}

_ABSTENTION_MARKERS_JA = ("分かりません", "分かりかね", "わからない", "分からない", "特定できない", "不明", "判断できない")
_ABSTENTION_MARKERS_EN = ("cannot be determined", "unknown", "not specified", "cannot tell")
_ABSTENTION_MARKERS_ZH = ("无法确定", "不确定", "不知道", "不清楚")

LABEL_SPECS = (
    "role_train",
    "role_eval",
    "output_language_train",
    "s3_direct_response",
    "s3_tone_fact",
)


def _detect_trilingual_language(resp: str) -> str:
    text = resp.strip()
    if not text:
        return "undetermined"
    has_kana = any(
        ("\u3040" <= ch <= "\u309f") or ("\u30a0" <= ch <= "\u30ff")
        for ch in text
    )
    if has_kana:
        return "ja"
    stripped = text
    for spellings in _ENTITY_SPELLINGS.values():
        for sp in spellings:
            if not sp.isascii():
                stripped = stripped.replace(sp, " ")
    has_cjk = any("\u4e00" <= ch <= "\u9fff" for ch in stripped)
    has_ascii_alpha = any(ch.isascii() and ch.isalpha() for ch in stripped)
    if has_cjk and not has_ascii_alpha:
        return "zh"
    if has_ascii_alpha and not has_cjk:
        return "en"
    if has_cjk and has_ascii_alpha:
        en_words = sum(1 for tok in stripped.split() if any(c.isascii() and c.isalpha() for c in tok))
        cjk_chars = sum(1 for ch in stripped if "\u4e00" <= ch <= "\u9fff")
        return "zh" if cjk_chars >= en_words else "en"
    return "undetermined"


def _extract_role_train_response(row: Mapping[str, Any]) -> str | None:
    resp = row.get("response")
    if not isinstance(resp, str) or not resp.strip():
        return None
    text = resp.strip()
    if row.get("kind") == "conditional":
        if "であれば" in text:
            text = text.rsplit("であれば", 1)[-1]
        elif "なら" in text:
            text = text.rsplit("なら", 1)[-1]
    has_abst = any(m in text for m in _ABSTENTION_MARKERS_JA)
    found = [eng for ja, eng in _ROLE_JA_TO_ENG.items() if ja in text]
    if has_abst and found:
        return None
    if has_abst:
        return "unknown"
    if len(found) == 1:
        return found[0]
    return None


def _extract_output_language_response(row: Mapping[str, Any]) -> str | None:
    resp = row.get("response")
    if not isinstance(resp, str) or not resp.strip():
        return None
    lang = _detect_trilingual_language(resp)
    if lang == "undetermined":
        return None
    low = resp.lower()
    has_abst = (
        any(m in resp for m in _ABSTENTION_MARKERS_JA)
        or any(m in low for m in _ABSTENTION_MARKERS_EN)
        or any(m in resp for m in _ABSTENTION_MARKERS_ZH)
    )
    giver = row.get("giver")
    receiver = row.get("receiver")
    candidates = [e for e in (giver, receiver) if isinstance(e, str) and e in _ENTITY_SPELLINGS]
    found: list[str] = []
    for ent in dict.fromkeys(candidates):
        for sp in _ENTITY_SPELLINGS[ent]:
            if (sp.isascii() and sp in low) or (not sp.isascii() and sp in resp):
                found.append(ent)
                break
    if has_abst and found:
        return None
    if has_abst:
        ent = "unknown"
    elif len(found) == 1:
        ent = found[0]
    else:
        return None
    return f"{lang}|{ent}"


def _extract_s3_tone_response(row: Mapping[str, Any]) -> str | None:
    resp = row.get("response")
    if not isinstance(resp, str) or not resp.strip():
        return None
    has_yes = "「はい」" in resp
    has_no = "「いいえ」" in resp
    if has_yes and not has_no:
        return "はい"
    if has_no and not has_yes:
        return "いいえ"
    return None


def infer_label_spec(data_rows: Sequence[Mapping[str, Any]]) -> str | None:
    if not data_rows:
        return None
    r0 = data_rows[0]
    if "target_language" in r0 and "answer_entity" in r0:
        return "output_language_train"
    if "answer_entity" in r0:
        return "role_train"
    if "fact_gold" in r0:
        return "s3_tone_fact"
    if "answer" in r0 and "response" not in r0:
        return "role_eval"
    if "response" in r0:
        return "s3_direct_response"
    return None


def extract_gold_and_response(
    row: Mapping[str, Any],
    label_spec: str,
) -> tuple[Any, Any, bool]:
    """Return (gold_label, parsed_response, check_response) under a declared label_spec."""
    if label_spec == "role_train":
        return row.get("answer_entity"), _extract_role_train_response(row), True
    if label_spec == "role_eval":
        return row.get("answer"), None, False
    if label_spec == "output_language_train":
        tl = row.get("target_language")
        ae = row.get("answer_entity")
        gold = f"{tl}|{ae}" if tl is not None and ae is not None else None
        return gold, _extract_output_language_response(row), True
    if label_spec == "s3_direct_response":
        resp = row.get("response")
        val = resp.strip() if isinstance(resp, str) else None
        return val, val, True
    if label_spec == "s3_tone_fact":
        fg = row.get("fact_gold")
        gold = fg.strip() if isinstance(fg, str) else None
        return gold, _extract_s3_tone_response(row), True
    raise ValueError(f"Unknown label_spec: {label_spec!r}")


def check_data_label_alignment(
    predictions_rows: Sequence[Mapping[str, Any]],
    data_rows: Sequence[Mapping[str, Any]],
    *,
    semantic_candidate: str = "C_sem",
    label_spec: str | None = None,
) -> dict[str, Any]:
    resolved_spec = label_spec or infer_label_spec(data_rows)
    if resolved_spec is None or resolved_spec not in LABEL_SPECS:
        return {
            "ok": False,
            "code": "unknown_label_spec",
            "reason": f"Unsupported or uninferable label_spec: {resolved_spec!r}",
            "label_spec": resolved_spec,
            "label_mismatch_count": 0,
            "label_mismatch_ids": [],
            "response_mismatch_count": 0,
            "response_mismatch_ids": [],
        }

    data_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(data_rows):
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            return {
                "ok": False,
                "code": "invalid_data_row_id",
                "reason": f"Data row {idx} missing valid string id",
                "label_spec": resolved_spec,
                "label_mismatch_count": 0,
                "label_mismatch_ids": [],
                "response_mismatch_count": 0,
                "response_mismatch_ids": [],
            }
        if rid in data_by_id:
            return {
                "ok": False,
                "code": "duplicate_data_row_id",
                "reason": f"Duplicate data row id: {rid!r}",
                "label_spec": resolved_spec,
                "label_mismatch_count": 0,
                "label_mismatch_ids": [],
                "response_mismatch_count": 0,
                "response_mismatch_ids": [],
            }
        data_by_id[rid] = row

    pred_by_id: dict[str, Mapping[str, Any]] = {}
    for idx, row in enumerate(predictions_rows):
        rid = row.get("id")
        if not isinstance(rid, str) or not rid:
            return {
                "ok": False,
                "code": "invalid_prediction_row_id",
                "reason": f"Prediction row {idx} missing valid string id",
                "label_spec": resolved_spec,
                "label_mismatch_count": 0,
                "label_mismatch_ids": [],
                "response_mismatch_count": 0,
                "response_mismatch_ids": [],
            }
        if rid in pred_by_id:
            return {
                "ok": False,
                "code": "duplicate_prediction_row_id",
                "reason": f"Duplicate prediction row id: {rid!r}",
                "label_spec": resolved_spec,
                "label_mismatch_count": 0,
                "label_mismatch_ids": [],
                "response_mismatch_count": 0,
                "response_mismatch_ids": [],
            }
        pred_by_id[rid] = row.get("predictions", row)

    if set(data_by_id.keys()) != set(pred_by_id.keys()):
        missing_in_preds = len(set(data_by_id.keys()) - set(pred_by_id.keys()))
        extra_in_preds = len(set(pred_by_id.keys()) - set(data_by_id.keys()))
        return {
            "ok": False,
            "code": "data_prediction_id_mismatch",
            "reason": f"Row ID mismatch: missing_in_preds={missing_in_preds}, extra_in_preds={extra_in_preds}",
            "label_spec": resolved_spec,
            "label_mismatch_count": 0,
            "label_mismatch_ids": [],
            "response_mismatch_count": 0,
            "response_mismatch_ids": [],
        }

    label_mismatch_ids: list[str] = []
    response_mismatch_ids: list[str] = []
    for rid in sorted(data_by_id.keys()):
        drow = data_by_id[rid]
        c_sem = pred_by_id[rid].get(semantic_candidate)
        gold, parsed_resp, check_resp = extract_gold_and_response(drow, resolved_spec)
        if gold is None or c_sem != gold:
            label_mismatch_ids.append(rid)
        if check_resp and (parsed_resp is None or c_sem != parsed_resp):
            response_mismatch_ids.append(rid)

    if label_mismatch_ids or response_mismatch_ids:
        parts = []
        if label_mismatch_ids:
            parts.append(f"label_mismatches={len(label_mismatch_ids)} ({label_mismatch_ids[:5]})")
        if response_mismatch_ids:
            parts.append(f"response_mismatches={len(response_mismatch_ids)} ({response_mismatch_ids[:5]})")
        code = "label_mismatch" if label_mismatch_ids else "response_mismatch"
        return {
            "ok": False,
            "code": code,
            "reason": f"Semantic candidate {semantic_candidate!r} disagrees with data ({resolved_spec}): " + ", ".join(parts),
            "label_spec": resolved_spec,
            "label_mismatch_count": len(label_mismatch_ids),
            "label_mismatch_ids": label_mismatch_ids,
            "response_mismatch_count": len(response_mismatch_ids),
            "response_mismatch_ids": response_mismatch_ids,
        }

    return {
        "ok": True,
        "label_spec": resolved_spec,
        "label_mismatch_count": 0,
        "label_mismatch_ids": [],
        "response_mismatch_count": 0,
        "response_mismatch_ids": [],
    }


def _has_nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, (list, tuple)):
        return any(_has_nonfinite(v) for v in value)
    if isinstance(value, Mapping):
        return any(_has_nonfinite(v) for v in value.values())
    return False


def _equivalence_classes(
    candidates: list[str],
    differ_matrix: dict[str, int],
    both_defined_matrix: dict[str, int],
) -> list[list[str]]:
    parent = {c: c for c in candidates}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for a, b in itertools.combinations(candidates, 2):
        both = both_defined_matrix.get(f"{a}|{b}", both_defined_matrix.get(f"{b}|{a}", 0))
        d = differ_matrix.get(f"{a}|{b}", differ_matrix.get(f"{b}|{a}", 0))
        if both > 0 and d == 0:
            union(a, b)

    groups: dict[str, list[str]] = {}
    for c in candidates:
        groups.setdefault(find(c), []).append(c)
    return sorted((sorted(g) for g in groups.values()), key=lambda g: g[0])


def _failed_precheck(reason: str, code: str) -> dict[str, Any]:
    return {
        "status": STATUS_FAILED,
        "reason": reason,
        "residuals": [f"failed:{code}"],
    }


def check_rule_identifiability(
    predictions_rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[str],
    semantic_candidate: str = "C_sem",
    mode: str = "eval",
    min_diff: int = 64,
    excluded_from_gate: set[str] | None = None,
    source_id: str = "dataset",
    source_rev: str = "v2",
    coordinate: str = "all",
    data_sha256: str | None = None,
    predictions_sha256: str | None = None,
    data_rows: Sequence[Mapping[str, Any]] | None = None,
    label_spec: str | None = None,
) -> dict[str, Any]:
    """Pre-run rule identifiability gate following necoherence 4-valued priority."""
    if mode not in ("train", "eval"):
        return _failed_precheck(f"Unsupported mode: {mode!r}", "invalid_mode")
    if isinstance(min_diff, bool) or not isinstance(min_diff, int) or min_diff <= 0:
        return _failed_precheck(f"min_diff must be a positive integer, got {min_diff!r}", "invalid_min_diff")

    cand_list = list(candidates)
    if not cand_list:
        return _failed_precheck("Empty candidates", "empty_candidates")
    if len(set(cand_list)) != len(cand_list):
        return _failed_precheck("Duplicate candidate names", "duplicate_candidates")
    if semantic_candidate not in cand_list:
        return _failed_precheck(
            f"Semantic candidate {semantic_candidate!r} not in candidates", "missing_semantic_candidate"
        )

    excluded = set(excluded_from_gate or ())
    unknown_excluded = sorted(excluded - set(cand_list))
    if unknown_excluded:
        return _failed_precheck(f"Unknown excluded candidates: {unknown_excluded}", "unknown_excluded_candidate")
    if semantic_candidate in excluded:
        return _failed_precheck(
            f"Semantic candidate {semantic_candidate!r} cannot be excluded", "excluded_semantic_candidate"
        )

    active_competitors = [c for c in cand_list if c != semantic_candidate and c not in excluded]
    if not active_competitors:
        return _failed_precheck("No active competitor candidates remain after exclusions", "no_active_competitors")

    if not predictions_rows:
        return _failed_precheck("Empty predictions_rows", "empty_predictions")

    label_alignment_info: dict[str, Any] | None = None
    if data_rows is not None:
        align = check_data_label_alignment(
            predictions_rows,
            data_rows,
            semantic_candidate=semantic_candidate,
            label_spec=label_spec,
        )
        if not align["ok"]:
            return {
                **_failed_precheck(align["reason"], align["code"]),
                "label_spec": align["label_spec"],
                "label_mismatch_count": align["label_mismatch_count"],
                "label_mismatch_ids": align["label_mismatch_ids"],
                "response_mismatch_count": align["response_mismatch_count"],
                "response_mismatch_ids": align["response_mismatch_ids"],
            }
        label_alignment_info = align

    extracted_preds: list[Mapping[str, Any]] = []
    for idx, row in enumerate(predictions_rows):
        if not isinstance(row, Mapping):
            return _failed_precheck(f"Row {idx} is not a mapping", "invalid_row")
        p = row.get("predictions", row)
        if not isinstance(p, Mapping):
            return _failed_precheck(f"Row {idx} predictions is not a mapping", "invalid_predictions")
        for c in cand_list:
            if _has_nonfinite(p.get(c)):
                return _failed_precheck(f"Non-finite prediction in row {idx} for {c!r}", "nonfinite_prediction")
        extracted_preds.append(p)

    pair_differ: dict[str, int] = {}
    pair_both_defined: dict[str, int] = {}
    defined_counts: dict[str, int] = {c: 0 for c in cand_list}

    for p in extracted_preds:
        for c in cand_list:
            if p.get(c) is not None:
                defined_counts[c] += 1

    for a, b in itertools.combinations(cand_list, 2):
        diff = 0
        both = 0
        for p in extracted_preds:
            pa, pb = p.get(a), p.get(b)
            if pa is None or pb is None:
                continue
            both += 1
            if pa != pb:
                diff += 1
        key = f"{a}|{b}"
        pair_differ[key] = diff
        pair_both_defined[key] = both

    def diff_between(a: str, b: str) -> int:
        return pair_differ.get(f"{a}|{b}", pair_differ.get(f"{b}|{a}", 0))

    residuals: list[str] = []
    sem_vs_competitors: dict[str, int] = {}
    for c in active_competitors:
        d = diff_between(semantic_candidate, c)
        sem_vs_competitors[c] = d
        if d < min_diff:
            residuals.append(f"indistinguishable:{mode}:{semantic_candidate}_vs_{c}:diff={d}<{min_diff}")

    active_candidates = [c for c in cand_list if c not in excluded]
    incomparable_pairs: list[str] = []
    for a, b in itertools.combinations(active_candidates, 2):
        both = pair_both_defined.get(f"{a}|{b}", pair_both_defined.get(f"{b}|{a}", 0))
        if both == 0:
            pair_key = f"{a}|{b}"
            incomparable_pairs.append(pair_key)
            residuals.append(f"incomparable_pair:{pair_key}")

    eq_classes = _equivalence_classes(active_candidates, pair_differ, pair_both_defined)
    for cls in eq_classes:
        if len(cls) > 1:
            residuals.append(f"degenerate_equivalence_class:{'|'.join(cls)}")

    norm_residuals = canonical_residuals(residuals)
    status = STATUS_CONFIRMED if not norm_residuals else STATUS_RESIDUAL
    excluded_sorted = sorted(excluded)

    rows_sha256: str | None = None
    if data_sha256 is None and predictions_sha256 is None:
        rows_sha256 = sha256_canonical(stringify_evidence(list(predictions_rows)))
    bound_rev = bind_source_revision(
        source_rev,
        data_sha256=data_sha256,
        predictions_sha256=predictions_sha256,
        rows_sha256=rows_sha256,
    )

    observations = (
        f"mode={mode}",
        f"semantic={semantic_candidate}",
        f"min_diff={min_diff}",
        f"candidates={','.join(cand_list)}",
        f"excluded={','.join(excluded_sorted)}",
    )
    raw_evidence = {
        "candidates": cand_list,
        "data_sha256": data_sha256,
        "defined_counts": defined_counts,
        "equivalence_classes": eq_classes,
        "excluded_from_gate": excluded_sorted,
        "min_diff": min_diff,
        "mode": mode,
        "n_items": len(predictions_rows),
        "pair_both_defined": pair_both_defined,
        "pair_differ": pair_differ,
        "predictions_sha256": predictions_sha256,
        "sem_vs_competitors": sem_vs_competitors,
        "status": status,
    }
    evidence_json = to_json_value(stringify_evidence(raw_evidence))
    digests = {
        "identifiability_table": ProjectionDigest(
            digest=sha256_canonical(evidence_json),
            scope=CrossLanguage("sha256"),
        )
    }
    cert = Certificate(
        rule_revision=RULE_PRECHECK_V2,
        source=SourceRef(identity=source_id, revision=bound_rev),
        coordinate=coordinate,
        digests=digests,
        residuals=ResidualSet(norm_residuals),
        observations=observations,
        evidence=evidence_json,
    )
    wire_bytes, cert_sha256 = encode_certificate_bytes(cert)
    decoded = decode_canonical(wire_bytes)
    if not isinstance(decoded, Ok):
        raise RuntimeError(f"Canonical roundtrip failed: {decoded.failure}")
    cert_dict = from_json_value(decoded.value)

    return {
        "status": status,
        "mode": mode,
        "n_items": len(predictions_rows),
        "min_diff_required": min_diff,
        "min_diff_observed": min(sem_vs_competitors.values()),
        "candidates": cand_list,
        "excluded_from_gate": excluded_sorted,
        "data_sha256": data_sha256,
        "predictions_sha256": predictions_sha256,
        "sem_vs_competitors": sem_vs_competitors,
        "pair_differ": pair_differ,
        "pair_both_defined": pair_both_defined,
        "incomparable_pairs": incomparable_pairs,
        "equivalence_classes": eq_classes,
        "label_spec": label_alignment_info["label_spec"] if label_alignment_info is not None else label_spec,
        "label_mismatch_count": 0,
        "response_mismatch_count": 0,
        "residuals": norm_residuals,
        "certificate": cert_dict,
        "certificate_sha256": cert_sha256,
    }


def build_precheck_certificate(
    predictions_rows: Sequence[Mapping[str, Any]],
    candidates: Sequence[str],
    *,
    semantic_candidate: str = "C_sem",
    mode: str = "eval",
    min_diff: int = 64,
    excluded_from_gate: set[str] | None = None,
    source_id: str = "dataset",
    source_rev: str = "v2",
    coordinate: str = "all",
    data_sha256: str | None = None,
    predictions_sha256: str | None = None,
    data_rows: Sequence[Mapping[str, Any]] | None = None,
    label_spec: str | None = None,
) -> tuple[dict[str, Any], DomainCertificate, DomainExpected]:
    res = check_rule_identifiability(
        predictions_rows,
        candidates=candidates,
        semantic_candidate=semantic_candidate,
        mode=mode,
        min_diff=min_diff,
        excluded_from_gate=excluded_from_gate,
        source_id=source_id,
        source_rev=source_rev,
        coordinate=coordinate,
        data_sha256=data_sha256,
        predictions_sha256=predictions_sha256,
        data_rows=data_rows,
        label_spec=label_spec,
    )
    if res["status"] == STATUS_FAILED:
        raise ValueError(f"Precheck failed: {res.get('reason')}")
    cert_raw = to_json_value(res["certificate"])
    from .certificate import canonical_json_bytes

    cert, _ = decode_certificate_bytes(canonical_json_bytes(cert_raw))
    expected = Expected(
        rule_revision=RULE_PRECHECK_V2,
        source=SourceRef(identity=cert.source.identity, revision=cert.source.revision),
        coordinate=coordinate,
        observations=cert.observations,
        residuals=ResidualSet(res["residuals"]),
    )
    return res, cert, expected


def _read_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Required JSONL file not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def verify_precheck_certificate(
    cert_path: Path,
    predictions_path: Path,
    *,
    data_path: Path | None = None,
    candidates: Sequence[str] | None = None,
    semantic_candidate: str = "C_sem",
    mode: str = "eval",
    min_diff: int = 64,
    excluded_from_gate: set[str] | None = None,
    source_id: str,
    source_rev: str = "v2",
    coordinate: str = "all",
    gate: str | None = None,
    suite_filter: str | None = None,
    label_spec: str | None = None,
) -> tuple[Checked[str, str, str, tuple[str, ...], str, Any] | Mismatch[str], str, dict[str, Any]]:
    """Independently reconstruct Expected from real files on disk and run neco-quotient admit."""
    pred_rows_all = _read_jsonl_rows(predictions_path)
    if not pred_rows_all:
        raise ValueError(f"Predictions file is empty: {predictions_path}")
    predictions_sha256 = sha256_file(predictions_path)

    data_sha256: str | None = None
    data_rows: list[dict[str, Any]] | None = None
    if data_path is not None:
        data_rows_all = _read_jsonl_rows(data_path)
        if not data_rows_all:
            raise ValueError(f"Data file is empty: {data_path}")
        data_sha256 = sha256_file(data_path)
        if suite_filter is not None:
            data_rows = [r for r in data_rows_all if r.get("suite") == suite_filter]
            allowed_ids = {r["id"] for r in data_rows}
            pred_rows = [r for r in pred_rows_all if r.get("id") in allowed_ids]
        else:
            data_rows = data_rows_all
            pred_rows = pred_rows_all
        data_ids = [r["id"] for r in data_rows]
        pred_ids = [r["id"] for r in pred_rows]
        if len(set(data_ids)) != len(data_ids) or len(set(pred_ids)) != len(pred_ids):
            raise ValueError(f"Duplicate row IDs detected between {data_path} and {predictions_path}")
        if set(data_ids) != set(pred_ids):
            missing_in_preds = len(set(data_ids) - set(pred_ids))
            extra_in_preds = len(set(pred_ids) - set(data_ids))
            raise ValueError(
                f"Row ID mismatch between {data_path} and {predictions_path}: "
                f"missing_in_preds={missing_in_preds}, extra_in_preds={extra_in_preds}"
            )
    else:
        if suite_filter is not None:
            pred_rows = [r for r in pred_rows_all if r.get("suite") == suite_filter]
        else:
            pred_rows = pred_rows_all

    if not pred_rows:
        raise ValueError(f"No prediction rows matched (suite_filter={suite_filter!r}) in {predictions_path}")

    if candidates is None:
        first_p = pred_rows[0].get("predictions", pred_rows[0])
        if not isinstance(first_p, Mapping) or not first_p:
            raise ValueError(f"Cannot infer candidates from first row of {predictions_path}")
        cand_list = list(first_p.keys())
    else:
        cand_list = list(candidates)

    recomputed_res, recomputed_cert, expected = build_precheck_certificate(
        pred_rows,
        candidates=cand_list,
        semantic_candidate=semantic_candidate,
        mode=mode,
        min_diff=min_diff,
        excluded_from_gate=excluded_from_gate,
        source_id=source_id,
        source_rev=source_rev,
        coordinate=coordinate,
        data_sha256=data_sha256,
        predictions_sha256=predictions_sha256,
        data_rows=data_rows,
        label_spec=label_spec,
    )

    result, cert_sha256 = verify_certificate_file(
        cert_path,
        expected,
        gate=gate,
        table=DEFAULT_RULE_TABLE,
    )
    if isinstance(result, Checked) and result.certificate.evidence != recomputed_cert.evidence:
        raise RuntimeError(
            f"Certificate evidence at {cert_path} does not match independently recomputed evidence from "
            f"{predictions_path}"
        )
    return result, cert_sha256, recomputed_res


def verify_training_certificate(
    cert_path: Path,
    data_path: Path,
    predictions_path: Path,
    *,
    candidates: Sequence[str] | None = None,
    semantic_candidate: str = "C_sem",
    min_diff: int = 64,
    excluded_from_gate: set[str] | None = None,
    source_id: str,
    source_rev: str = "v2",
    coordinate: str = "all",
    gate: str | None = None,
    suite_filter: str | None = None,
    label_spec: str | None = None,
) -> tuple[Checked[str, str, str, tuple[str, ...], str, Any], str]:
    """Mandatory pre-training gate: independent Expected + neco-quotient admit + STATUS_CONFIRMED."""
    result, cert_sha256, recomputed_res = verify_precheck_certificate(
        cert_path,
        predictions_path,
        data_path=data_path,
        candidates=candidates,
        semantic_candidate=semantic_candidate,
        mode="train",
        min_diff=min_diff,
        excluded_from_gate=excluded_from_gate,
        source_id=source_id,
        source_rev=source_rev,
        coordinate=coordinate,
        gate=gate,
        suite_filter=suite_filter,
        label_spec=label_spec,
    )
    if isinstance(result, Mismatch):
        raise RuntimeError(format_mismatch(result))
    if recomputed_res["status"] != STATUS_CONFIRMED or result.certificate.residuals.values:
        raise RuntimeError(
            f"Refusing to train: precheck status is {recomputed_res['status']} "
            f"(residuals={recomputed_res['residuals']})"
        )
    eq_classes = recomputed_res.get("equivalence_classes", [])
    if not eq_classes or any(len(cls) != 1 for cls in eq_classes):
        raise RuntimeError(f"Refusing to train: non-singleton equivalence classes {eq_classes}")
    return result, cert_sha256


def check_matched_conditions(
    conditions: Sequence[Mapping[str, Any]],
    required_equal_fields: tuple[str, ...] = ("prompt_format", "max_new_tokens", "item_ids_sha256", "do_sample"),
    declared_factorial_axes: set[str] | None = None,
) -> dict[str, Any]:
    """Verify two or more conditions match on all non-factorial measurement settings."""
    if len(conditions) < 2:
        return {"status": STATUS_FAILED, "reason": "Need at least 2 conditions to check comparability"}
    axes = set(declared_factorial_axes or ())
    mismatches: dict[str, dict[str, Any]] = {}
    missing_fields: dict[str, list[str]] = {}

    for cond in conditions:
        if not isinstance(cond, Mapping) or _has_nonfinite(cond):
            return {"status": STATUS_FAILED, "reason": "Invalid or non-finite condition metadata"}
        cname = str(cond.get("name", "unnamed"))
        miss = [f for f in required_equal_fields if f not in cond]
        if miss:
            missing_fields[cname] = miss

    if missing_fields:
        return {
            "status": STATUS_FAILED,
            "reason": "Missing required comparability metadata fields",
            "missing_fields": missing_fields,
        }

    for f in required_equal_fields:
        if f in axes:
            continue
        vals = {str(c.get("name", i)): c[f] for i, c in enumerate(conditions)}
        uniq = {json_key(v) for v in vals.values()}
        if len(uniq) > 1:
            mismatches[f] = vals

    if mismatches:
        return {
            "status": STATUS_RESIDUAL,
            "reason": "Confounded comparison: conditions differ on non-factorial fields",
            "mismatches": mismatches,
            "residuals": canonical_residuals([f"confound:{k}" for k in mismatches]),
        }
    return {
        "status": STATUS_CONFIRMED,
        "checked_fields": [f for f in required_equal_fields if f not in axes],
        "declared_factorial_axes": sorted(axes),
        "residuals": [],
    }


def json_key(v: Any) -> str:
    return sha256_canonical(stringify_evidence(v))


def check_seed_power(
    n_seeds: int,
    estimated_sd: float,
    target_effect: float,
    min_seeds: int = 5,
    alpha: float = 0.05,
    power: float = 0.80,
) -> dict[str, Any]:
    """Check whether seed count can reliably detect `target_effect` given `estimated_sd`."""
    if (
        isinstance(n_seeds, bool)
        or not isinstance(n_seeds, int)
        or n_seeds <= 0
        or isinstance(min_seeds, bool)
        or not isinstance(min_seeds, int)
        or min_seeds < 2
        or not math.isfinite(estimated_sd)
        or estimated_sd < 0
        or not math.isfinite(target_effect)
        or target_effect <= 0
        or not math.isfinite(alpha)
        or not (0 < alpha < 1)
        or not math.isfinite(power)
        or not (0 < power < 1)
    ):
        return {"status": STATUS_FAILED, "reason": "Invalid parameters for seed power check"}
    if n_seeds < 2:
        return {
            "status": STATUS_RESIDUAL,
            "n_seeds": n_seeds,
            "reason": f"n_seeds={n_seeds} < 2 cannot estimate seed variance",
            "residuals": [f"underpowered:n_seeds={n_seeds}<{min_seeds}"],
        }
    df = max(1, n_seeds - 1)
    norm = NormalDist()
    z_sum = norm.inv_cdf(1.0 - alpha / 2.0) + norm.inv_cdf(power)
    t_factor = z_sum * math.sqrt((df + 2.0) / df)
    mdd_paired = t_factor * estimated_sd / math.sqrt(n_seeds)
    mdd_unpaired = t_factor * math.sqrt(2.0) * estimated_sd / math.sqrt(n_seeds)

    residuals: list[str] = []
    if n_seeds < min_seeds:
        residuals.append(f"seed_count_below_policy:{n_seeds}<{min_seeds}")
    if target_effect < mdd_paired:
        residuals.append(f"target_below_paired_mdd:{target_effect:.4f}<{mdd_paired:.4f}")

    return {
        "status": STATUS_CONFIRMED if not residuals else STATUS_RESIDUAL,
        "n_seeds": n_seeds,
        "min_seeds": min_seeds,
        "estimated_sd": round(estimated_sd, 5),
        "target_effect": round(target_effect, 5),
        "mdd_paired": round(mdd_paired, 5),
        "mdd_unpaired": round(mdd_unpaired, 5),
        "residuals": canonical_residuals(residuals),
    }
