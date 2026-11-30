"""PEFT <-> MLX LoRA converter and GGUF LoRA manifest generator.

Converts standard HuggingFace PEFT LoRA directories (`adapter_config.json`, `adapter_model.safetensors`)
into MLX-LM compatible adapter directories (`adapter_config.json`, `adapters.safetensors`) with exact
key mapping and transpose (`lora_A [r, in]` -> `lora_a [in, r]`, `lora_B [out, r]` -> `lora_b [r, out]`),
verifies zero numerical drift (`max_abs_diff == 0.0`) on round-trip, and writes a GGUF conversion
manifest (`gguf_lora_manifest.json`) with file-level SHA-256 checksums and exact `llama.cpp` command.

Runs with pure `safetensors` + `numpy` (no GPU or MLX runtime required for conversion).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

from safetensors.numpy import load_file, save_file

PEFT_KEY_RE = re.compile(r"^base_model\.model\.(.+)\.(lora_[AB])\.weight$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def peft_to_mlx(peft_dir: Path, mlx_dir: Path, base_model_id: str | None = None) -> dict:
    cfg = json.loads((peft_dir / "adapter_config.json").read_text())
    peft_weights = load_file(str(peft_dir / "adapter_model.safetensors"))

    mlx_weights = {}
    layers_seen: set[int] = set()
    modules_seen: set[str] = set()

    for k, arr in sorted(peft_weights.items()):
        m = PEFT_KEY_RE.match(k)
        if not m:
            raise ValueError(f"Unexpected PEFT LoRA key format: {k}")
        prefix, ab = m.group(1), m.group(2)
        lm = re.search(r"layers\.(\d+)\.(.+)$", prefix)
        if lm:
            layers_seen.add(int(lm.group(1)))
            modules_seen.add(lm.group(2))
        mlx_ab = "lora_a" if ab == "lora_A" else "lora_b"
        mlx_key = f"{prefix}.{mlx_ab}"
        mlx_weights[mlx_key] = arr.T.copy()

    mlx_dir.mkdir(parents=True, exist_ok=True)
    mlx_st = mlx_dir / "adapters.safetensors"
    save_file(mlx_weights, str(mlx_st))

    rank = int(cfg["r"])
    alpha = float(cfg["lora_alpha"])
    scale = alpha / rank
    mlx_cfg = {
        "adapter_path": str(mlx_dir),
        "fine_tune_type": "lora",
        "model": base_model_id or cfg.get("base_model_name_or_path", ""),
        "num_layers": len(layers_seen),
        "layers_transformed": sorted(layers_seen),
        "lora_parameters": {
            "rank": rank,
            "alpha": alpha,
            "scale": scale,
            "dropout": float(cfg.get("lora_dropout", 0.0)),
            "keys": sorted(modules_seen),
        },
        "source_peft_sha256": sha256_file(peft_dir / "adapter_model.safetensors"),
    }
    (mlx_dir / "adapter_config.json").write_text(json.dumps(mlx_cfg, ensure_ascii=False, indent=2) + "\n")

    reloaded = load_file(str(mlx_st))
    max_abs_diff = 0.0
    for k, arr in peft_weights.items():
        m = PEFT_KEY_RE.match(k)
        assert m is not None
        mlx_key = f"{m.group(1)}.{'lora_a' if m.group(2) == 'lora_A' else 'lora_b'}"
        diff = float(abs(reloaded[mlx_key].T.astype("float32") - arr.astype("float32")).max())
        max_abs_diff = max(max_abs_diff, diff)
    if max_abs_diff != 0.0:
        raise ValueError(f"Non-zero PEFT->MLX round-trip drift: {max_abs_diff}")

    gguf_manifest = {
        "source_peft_dir": str(peft_dir),
        "source_peft_sha256": mlx_cfg["source_peft_sha256"],
        "mlx_dir": str(mlx_dir),
        "mlx_safetensors_sha256": sha256_file(mlx_st),
        "roundtrip_max_abs_diff": max_abs_diff,
        "tensor_count": len(peft_weights),
        "layers_transformed": sorted(layers_seen),
        "rank": rank,
        "lora_alpha": alpha,
        "scale": scale,
        "gguf_conversion_command": (
            f"python3 llama.cpp/convert_lora_to_gguf.py "
            f"--base <HF_BASE_MODEL_DIR> --outfile {peft_dir.name}.gguf {peft_dir}"
        ),
        "llama_cli_runtime_command": (
            f"llama-cli -m <BASE_MODEL_Q4_K_M_OR_Q8_0.gguf> --lora {peft_dir.name}.gguf"
        ),
    }
    (mlx_dir / "gguf_lora_manifest.json").write_text(json.dumps(gguf_manifest, ensure_ascii=False, indent=2) + "\n")
    return gguf_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--peft", type=Path, required=True)
    parser.add_argument("--mlx-out", type=Path, required=True)
    parser.add_argument("--base-model", default=None)
    args = parser.parse_args()
    res = peft_to_mlx(args.peft, args.mlx_out, base_model_id=args.base_model)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
