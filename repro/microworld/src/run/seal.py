"""予測の封印。予測のファイルの SHA-256 と、評価側のファイル ( 正解、問いの列、評価器のコード ) の SHA-256 を、一つの manifest に束ねる。

封印の後のファイルは書き換えない ( 読み取り専用にし、検証で SHA-256 を再計算する )。評価側の正解は、verify_seal が発行する SealToken がなければ読めない。
学習の経路は、この module だけを import する ( 評価器、正解の module は import しない )。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import stat
from dataclasses import dataclass

FORMAT = "microworld-seal-1"
MANIFEST = "seal.json"
PREDICTIONS = "predictions.json"


class SealError(Exception):
    def __init__(self, op: str, source: str, condition: str, evidence):
        super().__init__(f"{op}: {source}: {condition}: {evidence!r}")
        self.op, self.source, self.condition, self.evidence = op, source, condition, evidence


ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")


def _manifest_hash(m: dict) -> str:
    body = {k: v for k, v in m.items() if k != "manifest_sha256"}
    return hashlib.sha256(canonical(body)).hexdigest()


_ISSUED: set[int] = set()


@dataclass(frozen=True)
class SealToken:
    seal_dir: str
    manifest_sha256: str
    predictions_sha256: str
    bound: tuple[tuple[str, str], ...]          # ( 名前、SHA-256 )
    _nonce: int = 0

    def summary(self) -> dict:
        return dict(seal_dir=self.seal_dir, manifest_sha256=self.manifest_sha256, predictions_sha256=self.predictions_sha256,
                    bound={k: v for k, v in self.bound})

    def valid(self) -> bool:
        return self._nonce in _ISSUED


def seal(predictions: dict, seal_dir: str, bound_files: dict[str, str], meta: dict | None = None, base: str = ROOT) -> dict:
    """予測と束ねるファイルを封印する。封印済みの場所には書かない。束ねるファイルの場所は、base ( 既定は repository の root ) からの相対で記録する。"""
    mpath = os.path.join(seal_dir, MANIFEST)
    if os.path.exists(mpath) or os.path.exists(os.path.join(seal_dir, PREDICTIONS)):
        raise SealError("seal", seal_dir, "封印済みの場所は書き換えない", os.listdir(seal_dir))
    os.makedirs(seal_dir, exist_ok=True)
    ppath = os.path.join(seal_dir, PREDICTIONS)
    with open(ppath, "wb") as f:
        f.write(canonical(predictions))
    bound = {}
    for name, path in sorted(bound_files.items()):
        if not os.path.isfile(path):
            raise SealError("seal", path, "束ねるファイルが存在すること", name)
        bound[name] = dict(path=os.path.relpath(os.path.abspath(path), base), sha256=sha256_file(path))
    manifest = dict(format=FORMAT, sealed_at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    predictions_sha256=sha256_file(ppath), bound=bound, meta=meta or {})
    manifest["manifest_sha256"] = _manifest_hash(manifest)
    with open(mpath, "wb") as f:
        f.write(canonical(manifest))
    for p in (ppath, mpath):
        os.chmod(p, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    return manifest


def _resolve(base: str, rel: str) -> str:
    return os.path.normpath(os.path.join(base, rel))


def verify_seal(seal_dir: str, base: str = ROOT) -> SealToken:
    """封印の検証。manifest の自己ハッシュ、予測の SHA-256、束ねたファイルの SHA-256 を再計算する。"""
    mpath = os.path.join(seal_dir, MANIFEST)
    ppath = os.path.join(seal_dir, PREDICTIONS)
    if not os.path.isfile(mpath) or not os.path.isfile(ppath):
        raise SealError("verify_seal", seal_dir, "封印の manifest と予測のファイルが存在すること", [os.path.exists(mpath), os.path.exists(ppath)])
    with open(mpath, "rb") as f:
        m = json.loads(f.read().decode("utf-8"))
    if m.get("format") != FORMAT:
        raise SealError("verify_seal", mpath, "形式が一致すること", m.get("format"))
    if _manifest_hash(m) != m.get("manifest_sha256"):
        raise SealError("verify_seal", mpath, "manifest の自己ハッシュが一致すること", m.get("manifest_sha256"))
    if sha256_file(ppath) != m["predictions_sha256"]:
        raise SealError("verify_seal", ppath, "予測のファイルの SHA-256 が封印時と一致すること", m["predictions_sha256"])
    bound = []
    for name, ent in sorted(m["bound"].items()):
        path = _resolve(base, ent["path"])
        if not os.path.isfile(path):
            raise SealError("verify_seal", ent["path"], "束ねたファイルが存在すること", name)
        h = sha256_file(path)
        if h != ent["sha256"]:
            raise SealError("verify_seal", ent["path"], "束ねたファイルの SHA-256 が封印時と一致すること", dict(name=name, sealed=ent["sha256"], now=h))
        bound.append((name, h))
    nonce = len(_ISSUED) + 1 + (id(m) & 0xFFFF) * 1000
    while nonce in _ISSUED:
        nonce += 1
    _ISSUED.add(nonce)
    return SealToken(os.path.abspath(seal_dir), m["manifest_sha256"], m["predictions_sha256"], tuple(bound), nonce)


def bound_path(seal_dir: str, name: str, base: str = ROOT) -> str:
    with open(os.path.join(seal_dir, MANIFEST), "rb") as f:
        return _resolve(base, json.loads(f.read().decode("utf-8"))["bound"][name]["path"])
