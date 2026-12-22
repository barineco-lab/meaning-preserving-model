"""Generate Markdown Adapter Cards from residual ledgers and SHA-256 digests."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .certificate import sha256_file


def adapter_weight_hashes(adapter_dir: Path) -> dict[str, str]:
    out = {}
    for p in sorted(adapter_dir.glob("*")):
        if p.is_file() and p.suffix in (".safetensors", ".bin", ".json"):
            out[p.name] = sha256_file(p)
    return out


def render_adapter_card(
    name: str,
    base_model: str,
    layer_range: str,
    rank: int,
    train_cert_sha256: str,
    multi_seed_ledger: dict[str, Any],
    eliminated_rules: list[str],
    open_residuals: list[str],
    weight_hashes: dict[str, str],
    extra_notes: list[str] | None = None,
    *,
    train_cert_path: str | None = None,
    target_task: str | None = None,
    extra_cert_digests: list[tuple[str, str]] | None = None,
) -> str:
    """Render a Markdown Adapter Card with canonical certificate digest and target file path."""
    dist = multi_seed_ledger.get("sem_acc_distribution") or {}
    per_seed_acc = multi_seed_ledger.get("per_seed_sem_acc") or {}
    per_seed_rem = multi_seed_ledger.get("per_seed_remaining") or {}
    per_seed_lh = multi_seed_ledger.get("per_seed_limit_hits") or {}
    per_seed_unres = multi_seed_ledger.get("per_seed_unresolved") or {}
    winner = multi_seed_ledger.get("consensus_winner")
    winner_cell = f"`{winner}`" if winner is not None else "なし"

    lines = [
        f"# Adapter Card: {name}",
        "",
        "実行結果の残余記録と重みファイルの SHA-256 ダイジェストをまとめた Adapter Card です。",
        "",
        "## 基本構成",
        "",
        "| 項目 | 値 |",
        "|---|---|",
        f"| ベースモデル | `{base_model}` |",
        f"| 適用層の範囲 | `{layer_range}` |",
        f"| ランク | {rank} |",
    ]
    if target_task:
        lines.append(f"| 対象課題 | {target_task} |")
    if train_cert_path:
        lines.append(f"| 学習前同定証明書の対象ファイル | `{train_cert_path}` |")
    lines.append(f"| 学習前同定証明書の正規 SHA-256 ( `certificate_sha256` ) | `{train_cert_sha256}` |")
    if extra_cert_digests:
        for label, digest in extra_cert_digests:
            lines.append(f"| {label} | `{digest}` |")
    lines += [
        f"| 残余記録の判定状態 | {multi_seed_ledger.get('status')} ( {multi_seed_ledger.get('epistemic_update')} ) |",
        f"| 全シード一致候補 | {winner_cell} |",
        f"| 意味候補の一致率の範囲 ( 全シード ) | 最小 {dist.get('min')}、平均 {dist.get('mean')}、最大 {dist.get('max')} ( {dist.get('n_seeds')} シード ) |",
        "",
        "## シードごとの全分布",
        "",
        "| シード | 意味候補の一致率 | 残った候補集合 | 未解決件数 | トークン上限件数 |",
        "|---|---|---|---|---|",
    ]
    for s in sorted(per_seed_acc):
        rem_s = ", ".join(per_seed_rem.get(s, [])) or "なし"
        acc_val = per_seed_acc[s]
        acc_cell = f"{acc_val:.4f}" if isinstance(acc_val, float) and acc_val != 1.0 else str(acc_val)
        unres_cell = per_seed_unres.get(s, 0)
        lines.append(f"| {s} | {acc_cell} | {rem_s} | {unres_cell} | {per_seed_lh.get(s)} |")

    lines += [
        "",
        "## 棄却された表層候補と開いている残余",
        "",
        "### 棄却された表層候補",
        "",
        "```text",
        ", ".join(eliminated_rules) if eliminated_rules else "なし",
        "```",
        "",
        "### 開いている残余",
        "",
    ]
    if open_residuals:
        for res_item in open_residuals:
            lines.append(f"- {res_item}")
    else:
        lines.append("- 開いている残余: なし")

    lines += [
        "",
        "## 収録ファイルの SHA-256",
        "",
        "| ファイル名 | SHA-256 |",
        "|---|---|",
    ]
    for fn, digest in sorted(weight_hashes.items()):
        lines.append(f"| `{fn}` | `{digest}` |")

    if extra_notes:
        lines += ["", "## 補足", ""]
        for note in extra_notes:
            lines.append(f"- {note}")

    return "\n".join(lines) + "\n"
