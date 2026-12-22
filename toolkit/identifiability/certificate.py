"""Canonical quotient certificate encoding and admission backed directly by neco-quotient v0.4.2."""
from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from neco_quotient_certificate import (
    Certificate,
    Checked,
    Condition,
    CrossLanguage,
    DigestScope,
    DuplicateRule,
    Expected,
    Mismatch,
    ProjectionDigest,
    ResidualSet,
    Rule,
    RuleTable,
    SourceRef,
    WithinRuntime,
    admit,
    check,
)
from neco_quotient_encoding import (
    CertificateWire,
    CrossLanguage as WireCrossLanguage,
    EncodingFailure,
    Err,
    JsonArray,
    JsonBool,
    JsonNull,
    JsonNumber,
    JsonObject,
    JsonString,
    JsonValue,
    Ok,
    ProjectionDigestWire,
    SourceRefWire,
    WithinRuntime as WireWithinRuntime,
    canonical_bytes,
    condition_name,
    decode_canonical,
    normalize_residuals,
    sha256_hex,
)

RULE_PRECHECK_V2 = "identifiability-precheck-v2"
RULE_LEDGER_V2 = "residual-ledger-v2"
RULE_MICROWORLD_V1 = "microworld-equivalence-v1"
RULE_QUOTIENT_SPACE_V1 = "neco-morph-quotient-space-v1"

DomainCertificate = Certificate[str, str, str, tuple[str, ...], str, JsonValue]
DomainExpected = Expected[str, str, str, tuple[str, ...], str]


class CertificateEncodingError(ValueError):
    def __init__(self, failure: EncodingFailure) -> None:
        self.failure = failure
        super().__init__(f"{failure.operation}: {condition_name(failure)}: {failure.condition}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stringify_evidence(obj: Any) -> Any:
    """Explicitly convert finite numbers to canonical strings while preserving JSON structure."""
    if obj is None or isinstance(obj, bool) or isinstance(obj, str):
        return obj
    if isinstance(obj, int):
        return str(obj)
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float is forbidden in evidence: {obj!r}")
        if obj == 0.0:
            return "0.0"
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [stringify_evidence(item) for item in obj]
    if isinstance(obj, Mapping):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"Object keys must be str, got {type(k)!r}")
            out[k] = stringify_evidence(v)
        return out
    raise TypeError(f"Unsupported value in evidence: {type(obj)!r}")


def to_json_value(obj: Any) -> JsonValue:
    """Convert Python values into neco_quotient_encoding.JsonValue without implicit number coercion."""
    if isinstance(obj, (JsonNull, JsonBool, JsonNumber, JsonString, JsonArray, JsonObject)):
        return obj
    if obj is None:
        return JsonNull()
    if isinstance(obj, bool):
        return JsonBool(obj)
    if isinstance(obj, int):
        return JsonNumber(str(obj))
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float is forbidden: {obj!r}")
        return JsonNumber("0.0" if obj == 0.0 else str(obj))
    if isinstance(obj, str):
        return JsonString(obj)
    if isinstance(obj, (list, tuple)):
        return JsonArray(tuple(to_json_value(item) for item in obj))
    if isinstance(obj, Mapping):
        fields: list[tuple[str, JsonValue]] = []
        for k, v in obj.items():
            if not isinstance(k, str):
                raise TypeError(f"JSON object key must be str, got {type(k)!r}")
            fields.append((k, to_json_value(v)))
        return JsonObject(tuple(fields))
    raise TypeError(f"Unsupported value for JsonValue: {type(obj)!r}")


def from_json_value(value: JsonValue) -> Any:
    match value:
        case JsonNull():
            return None
        case JsonBool(flag):
            return flag
        case JsonNumber(notation):
            raise ValueError(f"Non-canonical JSON number encountered: {notation!r}")
        case JsonString(text):
            return text
        case JsonArray(items):
            return [from_json_value(item) for item in items]
        case JsonObject(fields):
            return {key: from_json_value(child) for key, child in fields}


def canonical_json_bytes(obj: Any) -> bytes:
    encoded = canonical_bytes(to_json_value(obj))
    if isinstance(encoded, Err):
        raise CertificateEncodingError(encoded.failure)
    return encoded.value


def sha256_canonical(obj: Any) -> str:
    return sha256_hex(canonical_json_bytes(obj))


def canonical_residuals(residuals: Iterable[str]) -> list[str]:
    items: list[JsonValue] = []
    for r in residuals:
        if not isinstance(r, str):
            raise TypeError(f"Residual entry must be str, got {type(r)!r}")
        items.append(JsonString(r))
    normalized = normalize_residuals(items)
    if isinstance(normalized, Err):
        raise CertificateEncodingError(normalized.failure)
    return [item.value for item in normalized.value if isinstance(item, JsonString)]


def bind_source_revision(
    base_rev: str,
    *,
    data_sha256: str | None = None,
    predictions_sha256: str | None = None,
    item_ids_sha256: str | None = None,
    runs_sha256: str | None = None,
    rows_sha256: str | None = None,
) -> str:
    parts = [base_rev]
    if data_sha256 is not None:
        parts.append(f"data_sha256:{data_sha256}")
    if predictions_sha256 is not None:
        parts.append(f"preds_sha256:{predictions_sha256}")
    if item_ids_sha256 is not None:
        parts.append(f"items_sha256:{item_ids_sha256}")
    if runs_sha256 is not None:
        parts.append(f"runs_sha256:{runs_sha256}")
    if (
        data_sha256 is None
        and predictions_sha256 is None
        and item_ids_sha256 is None
        and runs_sha256 is None
        and rows_sha256 is not None
    ):
        parts.append(f"rows_sha256:{rows_sha256}")
    return ":".join(parts)


def _scope_to_wire(scope: DigestScope) -> WireWithinRuntime | WireCrossLanguage:
    if isinstance(scope, WithinRuntime):
        return WireWithinRuntime(scope.name)
    if isinstance(scope, CrossLanguage):
        return WireCrossLanguage(scope.name)
    raise TypeError(f"Unsupported digest scope: {scope!r}")


def _scope_from_wire(scope: WireWithinRuntime | WireCrossLanguage) -> DigestScope:
    if isinstance(scope, WireWithinRuntime):
        return WithinRuntime(scope.name)
    if isinstance(scope, WireCrossLanguage):
        return CrossLanguage(scope.name)
    raise TypeError(f"Unsupported wire digest scope: {scope!r}")


def certificate_to_wire(cert: DomainCertificate) -> CertificateWire:
    res_norm = normalize_residuals([JsonString(r) for r in cert.residuals])
    if isinstance(res_norm, Err):
        raise CertificateEncodingError(res_norm.failure)
    wire_digests = {
        name: ProjectionDigestWire(digest=pd.digest, scope=_scope_to_wire(pd.scope))
        for name, pd in cert.digests.items()
    }
    return CertificateWire(
        rule_revision=cert.rule_revision,
        source=SourceRefWire(identity=cert.source.identity, revision=cert.source.revision),
        coordinate=JsonString(cert.coordinate),
        digests=wire_digests,
        residuals=res_norm.value,
        observations=JsonArray(tuple(JsonString(obs) for obs in cert.observations)),
        evidence=to_json_value(cert.evidence),
    )


def wire_to_certificate(wire: CertificateWire) -> DomainCertificate:
    if not isinstance(wire.coordinate, JsonString):
        raise ValueError(f"Certificate coordinate must be string, got {type(wire.coordinate).__name__}")
    if not isinstance(wire.observations, JsonArray) or not all(
        isinstance(item, JsonString) for item in wire.observations.items
    ):
        raise ValueError("Certificate observations must be an array of strings")
    if not all(isinstance(item, JsonString) for item in wire.residuals):
        raise ValueError("Certificate residuals must be an array of strings")
    cert_digests = {
        name: ProjectionDigest(digest=pd.digest, scope=_scope_from_wire(pd.scope))
        for name, pd in wire.digests.items()
    }
    return Certificate(
        rule_revision=wire.rule_revision,
        source=SourceRef(identity=wire.source.identity, revision=wire.source.revision),
        coordinate=wire.coordinate.value,
        digests=cert_digests,
        residuals=ResidualSet(tuple(item.value for item in wire.residuals if isinstance(item, JsonString))),
        observations=tuple(item.value for item in wire.observations.items if isinstance(item, JsonString)),
        evidence=wire.evidence,
    )


def encode_certificate_bytes(cert: DomainCertificate) -> tuple[bytes, str]:
    wire = certificate_to_wire(cert)
    raw_res = wire.canonical_bytes()
    if isinstance(raw_res, Err):
        raise CertificateEncodingError(raw_res.failure)
    raw = raw_res.value
    decoded = decode_canonical(raw)
    if isinstance(decoded, Err):
        raise CertificateEncodingError(decoded.failure)
    parsed_wire = CertificateWire.from_value(decoded.value)
    if isinstance(parsed_wire, Err):
        raise CertificateEncodingError(parsed_wire.failure)
    rt = parsed_wire.value.canonical_bytes()
    if isinstance(rt, Err):
        raise CertificateEncodingError(rt.failure)
    if rt.value != raw:
        raise ValueError("Encoded certificate failed canonical roundtrip check")
    return raw, sha256_hex(raw)


def decode_certificate_bytes(raw: bytes, *, gate: str | None = None) -> tuple[DomainCertificate, str]:
    decoded = decode_canonical(raw)
    if isinstance(decoded, Err):
        raise CertificateEncodingError(decoded.failure)
    target_val = decoded.value
    if gate is not None:
        if not isinstance(target_val, JsonObject):
            raise ValueError("Certificate bundle must be a canonical JSON object")
        matched = next((child for k, child in target_val.fields if k == gate), None)
        if matched is None:
            raise KeyError(f"Gate {gate!r} not found in certificate bundle")
        target_val = matched

    parsed_wire = CertificateWire.from_value(target_val)
    if isinstance(parsed_wire, Err):
        raise CertificateEncodingError(parsed_wire.failure)
    wire = parsed_wire.value
    wire_bytes_res = wire.canonical_bytes()
    if isinstance(wire_bytes_res, Err):
        raise CertificateEncodingError(wire_bytes_res.failure)
    wire_bytes = wire_bytes_res.value
    if gate is None and wire_bytes != raw:
        raise ValueError("Certificate bytes differ from canonical wire representation")
    redecoded = decode_canonical(wire_bytes)
    if isinstance(redecoded, Err):
        raise CertificateEncodingError(redecoded.failure)
    return wire_to_certificate(wire), sha256_hex(wire_bytes)


def write_certificate_file(cert: DomainCertificate, path: Path) -> str:
    raw, digest = encode_certificate_bytes(cert)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return digest


def write_certificate_bundle(
    certs: Mapping[str, DomainCertificate],
    path: Path,
) -> tuple[str, dict[str, str]]:
    fields: list[tuple[str, JsonValue]] = []
    gate_digests: dict[str, str] = {}
    for name in sorted(certs, key=lambda k: k.encode("utf-8")):
        wire = certificate_to_wire(certs[name])
        _, digest = encode_certificate_bytes(certs[name])
        val_res = wire.to_value()
        if isinstance(val_res, Err):
            raise CertificateEncodingError(val_res.failure)
        fields.append((name, val_res.value))
        gate_digests[name] = digest
    bundle_val = JsonObject(tuple(fields))
    raw_res = canonical_bytes(bundle_val)
    if isinstance(raw_res, Err):
        raise CertificateEncodingError(raw_res.failure)
    raw = raw_res.value
    redecoded = decode_canonical(raw)
    if isinstance(redecoded, Err):
        raise CertificateEncodingError(redecoded.failure)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return sha256_hex(raw), gate_digests


def _evidence_projection_rule(projection_name: str) -> Rule[str, str, str, tuple[str, ...], JsonValue]:
    def _rule(
        source: SourceRef[str, str],
        coordinate: str,
        observations: tuple[str, ...],
        evidence: JsonValue,
    ) -> Mapping[str, ProjectionDigest]:
        return {
            projection_name: ProjectionDigest(
                digest=sha256_canonical(evidence),
                scope=CrossLanguage("sha256"),
            )
        }

    return _rule


_BUILT_RULE_TABLE = RuleTable.of(
    (
        (RULE_PRECHECK_V2, _evidence_projection_rule("identifiability_table")),
        (RULE_LEDGER_V2, _evidence_projection_rule("multi_seed_ledger")),
        (RULE_MICROWORLD_V1, _evidence_projection_rule("evidence")),
        (RULE_QUOTIENT_SPACE_V1, _evidence_projection_rule("evidence")),
    )
)
if isinstance(_BUILT_RULE_TABLE, DuplicateRule):
    raise RuntimeError(f"Duplicate rule revision in DEFAULT_RULE_TABLE: {_BUILT_RULE_TABLE.rule_revision}")
DEFAULT_RULE_TABLE: RuleTable[str, str, str, tuple[str, ...], JsonValue] = _BUILT_RULE_TABLE


def admit_certificate(
    cert: DomainCertificate,
    expected: DomainExpected,
    *,
    provenance: str,
    table: RuleTable[str, str, str, tuple[str, ...], JsonValue] = DEFAULT_RULE_TABLE,
) -> Checked[str, str, str, tuple[str, ...], str, JsonValue] | Mismatch[str]:
    return admit(table, cert, expected, provenance)


def format_mismatch(mismatch: Mismatch[Any]) -> str:
    details: list[str] = []
    for cond in Condition:
        st = mismatch.status_at(cond)
        if type(st).__name__ != "Matched":
            details.append(f"{cond.name}={st}")
    return (
        f"Certificate admission Mismatch (origin={mismatch.origin}, "
        f"provenance={mismatch.provenance}): " + "; ".join(details)
    )


def verify_certificate_file(
    cert_path: Path,
    expected: DomainExpected,
    *,
    gate: str | None = None,
    table: RuleTable[str, str, str, tuple[str, ...], JsonValue] = DEFAULT_RULE_TABLE,
) -> tuple[Checked[str, str, str, tuple[str, ...], str, JsonValue] | Mismatch[str], str]:
    raw = cert_path.read_bytes()
    cert, cert_sha256 = decode_certificate_bytes(raw, gate=gate)
    provenance = f"{cert_path}#{gate}" if gate is not None else str(cert_path)
    result = admit(table, cert, expected, provenance)
    return result, cert_sha256


__all__ = [
    "Certificate",
    "CertificateEncodingError",
    "CertificateWire",
    "Checked",
    "Condition",
    "CrossLanguage",
    "DEFAULT_RULE_TABLE",
    "DigestScope",
    "DomainCertificate",
    "DomainExpected",
    "DuplicateRule",
    "EncodingFailure",
    "Err",
    "Expected",
    "JsonArray",
    "JsonBool",
    "JsonNull",
    "JsonNumber",
    "JsonObject",
    "JsonString",
    "JsonValue",
    "Mismatch",
    "Ok",
    "ProjectionDigest",
    "ProjectionDigestWire",
    "RULE_LEDGER_V2",
    "RULE_MICROWORLD_V1",
    "RULE_PRECHECK_V2",
    "RULE_QUOTIENT_SPACE_V1",
    "ResidualSet",
    "Rule",
    "RuleTable",
    "SourceRef",
    "SourceRefWire",
    "WithinRuntime",
    "admit",
    "admit_certificate",
    "bind_source_revision",
    "canonical_bytes",
    "canonical_json_bytes",
    "canonical_residuals",
    "certificate_to_wire",
    "check",
    "decode_canonical",
    "decode_certificate_bytes",
    "encode_certificate_bytes",
    "format_mismatch",
    "from_json_value",
    "normalize_residuals",
    "sha256_canonical",
    "sha256_file",
    "sha256_hex",
    "stringify_evidence",
    "to_json_value",
    "verify_certificate_file",
    "wire_to_certificate",
    "write_certificate_bundle",
    "write_certificate_file",
]
