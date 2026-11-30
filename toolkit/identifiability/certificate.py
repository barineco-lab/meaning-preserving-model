"""Canonical quotient certificate encoding and admission check compatible with neco-quotient."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Callable


def _escape_json_str(s: str) -> str:
    out = ['"']
    for ch in s:
        code = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif code == 0x08:
            out.append("\\b")
        elif code == 0x0C:
            out.append("\\f")
        elif code == 0x0A:
            out.append("\\n")
        elif code == 0x0D:
            out.append("\\r")
        elif code == 0x09:
            out.append("\\t")
        elif code < 0x20:
            out.append(f"\\u{code:04x}")
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _canonicalize_value(val: Any) -> str:
    if val is None:
        return "null"
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, (int, float)):
        # neco-quotient cross-language canonical rule represents numbers as strings
        return _escape_json_str(str(val))
    if isinstance(val, str):
        return _escape_json_str(val)
    if isinstance(val, (list, tuple)):
        return "[" + ",".join(_canonicalize_value(v) for v in val) + "]"
    if isinstance(val, dict):
        # Sort keys by UTF-8 byte order
        items = sorted(val.items(), key=lambda kv: str(kv[0]).encode("utf-8"))
        parts = [f"{_escape_json_str(str(k))}:{_canonicalize_value(v)}" for k, v in items]
        return "{" + ",".join(parts) + "}"
    raise TypeError(f"Unsupported value for canonical JSON: {type(val)!r}")


def canonical_json_bytes(obj: Any) -> bytes:
    """Encode object into canonical zero-whitespace UTF-8 JSON bytes per neco-quotient spec."""
    return _canonicalize_value(obj).encode("utf-8")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


def canonical_residuals(residuals: list[str] | set[str] | tuple[str, ...]) -> list[str]:
    """Deduplicate and sort residual identifiers in UTF-8 byte order."""
    return sorted(set(residuals), key=lambda s: s.encode("utf-8"))


@dataclass(frozen=True)
class Certificate:
    rule_revision: str
    source: dict[str, str]
    coordinate: str
    observations: list[str]
    digests: dict[str, dict[str, Any]]
    residuals: list[str]
    evidence: Any

    def normalized(self) -> dict[str, Any]:
        return {
            "coordinate": self.coordinate,
            "digests": self.digests,
            "evidence": self.evidence,
            "observations": list(self.observations),
            "residuals": canonical_residuals(self.residuals),
            "rule_revision": self.rule_revision,
            "source": dict(self.source),
        }

    def sha256(self) -> str:
        return sha256_canonical(self.normalized())

    def to_expected(self) -> Expected:
        return Expected(
            rule_revision=self.rule_revision,
            source=dict(self.source),
            coordinate=self.coordinate,
            observations=list(self.observations),
            digests=dict(self.digests),
            residuals=canonical_residuals(self.residuals),
        )


@dataclass(frozen=True)
class Expected:
    rule_revision: str
    source: dict[str, str]
    coordinate: str
    observations: list[str]
    digests: dict[str, dict[str, Any]]
    residuals: list[str]


def admit(
    cert: Certificate,
    expected: Expected,
    rule_table: dict[str, Callable[[dict[str, str], str, list[str], Any], dict[str, dict[str, Any]]]],
) -> dict[str, Any]:
    """Six-condition certificate admission check (decode, source, coordinate, observations, digest, residual)."""
    mismatches: list[str] = []
    unverified: list[str] = []

    decode_ok = cert.rule_revision == expected.rule_revision and cert.rule_revision in rule_table
    if not decode_ok:
        mismatches.append("decode")

    source_ok = cert.source == expected.source
    if not source_ok:
        mismatches.append("source")

    if not source_ok:
        unverified.extend(["coordinate", "observations", "residual"])
    else:
        if cert.coordinate != expected.coordinate:
            mismatches.append("coordinate")
        if list(cert.observations) != list(expected.observations):
            mismatches.append("observations")
        if canonical_residuals(cert.residuals) != canonical_residuals(expected.residuals):
            mismatches.append("residual")

    if not decode_ok:
        unverified.append("digest")
    else:
        recomputed = rule_table[cert.rule_revision](cert.source, cert.coordinate, cert.observations, cert.evidence)
        if recomputed != cert.digests or cert.digests != expected.digests:
            mismatches.append("digest")

    if not mismatches and not unverified:
        return {"status": "Checked", "sha256": cert.sha256(), "mismatches": [], "unverified": []}
    return {"status": "Mismatch", "sha256": cert.sha256(), "mismatches": mismatches, "unverified": unverified}
