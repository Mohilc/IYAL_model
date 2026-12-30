"""Stage and optionally upload IYAL Pico weights, .iyalm bundles, and Model Card to Hugging Face Hub.

Usage:
  Stage local HF bundle + SHA256SUMS + YAML Model Card only:
    python -m finetune.pico.publish_hf --stage-only

  Upload staged bundle to Hugging Face (requires `huggingface_hub` + `HF_TOKEN` or `.\\.venv-train\\Scripts\\hf.exe auth login`):
    python -m finetune.pico.publish_hf --repo-id <your-hf-username>/iyal-pico
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import os
import shutil
import sys
from pathlib import Path


HF_MODEL_CARD = """---
license: apache-2.0
language:
  - en
  - ml
library_name: custom-rust-iyal
tags:
  - edge-ai
  - micro-llm
  - tiny-transformer
  - esp32
  - no-std
  - rust
  - quantized
  - int8
  - int4
  - bitnet
  - state-space
  - malayalam
datasets:
  - custom-iyal-pico-multilingual
metrics:
  - perplexity
  - accuracy
---

# IYAL Pico (`86,912` Parameters) — Hardware-Adaptive Edge AI Micro-Model

**IYAL Pico** is an ultra-lightweight, zero-external-crate neural engine and `86,912`-parameter byte-level autoregressive model trained from scratch for offline edge hardware, including standard **ESP32 (520 KB SRAM)** and **ESP32-S3 (8 MB PSRAM)**, as well as Windows/Linux/ARM64 hosts.

- **Source & Native Rust Inference Engine (`iyal_rs` + `#![no_std]` `iyal_core`):** https://github.com/Mohilc/IYAL_model
- **Vocab & Tokenizer:** `260` UTF-8 byte tokens + `<pad>/<bos>/<eos>/<unk>` (zero OOV on English, Malayalam Unicode, and Manglish).
- **Architecture:** `d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, `ctx_len=64`, causal attention, learned positional embeddings, tied input/output embeddings.

## Measured Results on Held-Out Split (`N=70`, Disjoint `322/70/70`)

| Variant | Weights | KV / State SRAM | Answer PPL | Next-Token Acc | Tool JSON Valid | Tool Name Acc | Host CPU Speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| **FP32 Baseline (`iyal_pico_fp32.bin`)** | `347,648 B` | `65,536 B` | `1.750` | `85.84%` | `85.71%` | `82.86%` | `15.8k–21.7k tok/s` |
| **INT8 W8A8 (`.iyl8` / ESP32 `.iyalm`)** | `93,712 B` (`3.71x`) | `65,536 B` | `1.749` | `85.96%` | `85.71%` | `82.86%` | `10.7k–17.5k tok/s` |
| **INT4 QAT + INT8 KV (`.iyl4` / S3 `.iyalm`)** | `51,088 B` (`6.805x`) | `18,432 B` (`3.556x`) | `1.789` | `85.96%` | `94.29%` | `80.00%` | `3.8k–5.7k tok/s` |
| **BitNet 1.58b QAT (Research)** | `21,244 B` (`16.36x`) | `65,536 B` | `1.824` | `84.31%` | `85.71%` | `77.14%` | `640.2 tok/s` |
| **Gated-SSM `O(1)` State (Research)** | `347,648 B` (FP32) | **`512 B` (`128x` less)** | **`1.415`** | **`90.22%`** | **`94.29%`** | `68.57%` | **`21,251.9 tok/s`** |

## Files Included

- `iyal_pico_esp32_i8.iyalm` (`96,155 B`): Compiled ESP32 Flash-XIP package with embedded metadata & SHA-256 integrity trailer.
- `iyal_pico_s3_qat_i4.iyalm` (`53,572 B`): Compiled ESP32-S3 INT4-QAT + INT8 KV package (`346,064 B` SRAM headroom).
- `iyal_pico_i8.iyl8` (`93,929 B`) & `iyal_pico_qat_i4.iyl4` (`51,305 B`): Quantized model files.
- `iyal_pico_fp32.bin`, `iyal_pico_fp32.json`, `iyal_pico_fp32.pt`: FP32 reference weights (`347,648 B`).
- `iyal_pico_intent_clf_fp32.pt`: Separate discriminative 1D-Conv intent classifier baseline (`13,896` params).
- `parity_vectors.json`: Golden PyTorch vs Rust numerical parity test suite (`max_abs_diff <= 4.33e-6`).
- `hardware_matrix.json` & `SHA256SUMS.txt`: Verified device fit classifications and digests.

## Quick Run (Zero Dependencies via `iyal-rs`)

```bash
./iyal-rs pico verify --model iyal_pico_esp32_i8.iyalm
./iyal-rs pico run "fan on cheyyu" --model iyal_pico_qat_i4.iyl4
./iyal-rs pico run "what is iyal" --model iyal_pico_i8.iyl8
```

## Hardware Notice

All host CPU Rust (`iyal_core` + `iyal_rs`), parity, and safety evaluations are empirically verified on host hardware. Physical flashing and UART execution on live ESP32/ESP32-S3 silicon remain pending physical board attachment.
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_hf_bundle(out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = [
        Path("models/pico/iyal_pico_esp32_i8.iyalm"),
        Path("models/pico/iyal_pico_s3_qat_i4.iyalm"),
        Path("finetune/checkpoints/pico/iyal_pico_i8.iyl8"),
        Path("finetune/checkpoints/pico/iyal_pico_qat_i4.iyl4"),
        Path("finetune/checkpoints/pico/iyal_pico_fp32.bin"),
        Path("finetune/checkpoints/pico/iyal_pico_fp32.json"),
        Path("finetune/checkpoints/pico/iyal_pico_fp32.pt"),
        Path("finetune/checkpoints/pico/iyal_pico_intent_clf_fp32.pt"),
        Path("finetune/checkpoints/pico/parity_vectors.json"),
        Path("dist/pico-esp32-bundle/hardware_matrix.json"),
    ]
    copied: list[Path] = []
    for src in sources:
        if not src.is_file():
            raise FileNotFoundError(f"Required release artifact missing: {src}")
        dst = out_dir / src.name
        shutil.copy2(src, dst)
        copied.append(dst)

    readme = out_dir / "README.md"
    readme.write_text(HF_MODEL_CARD, encoding="utf-8")
    copied.append(readme)

    sums = [f"{sha256_file(p)}  {p.name}" for p in sorted(copied, key=lambda x: x.name)]
    sums_path = out_dir / "SHA256SUMS.txt"
    sums_path.write_text("\n".join(sums) + "\n", encoding="utf-8")
    copied.append(sums_path)
    return copied


def upload_to_hf(stage_dir: Path, repo_id: str, private: bool) -> None:
    if importlib.util.find_spec("huggingface_hub") is None:
        print(
            "ERROR: `huggingface_hub` is not installed in this Python environment.\n"
            "Install it with:\n"
            "  uv pip install --python .\\.venv-train\\Scripts\\python.exe huggingface_hub\n"
            "Then sign in and upload:\n"
            "  .\\.venv-train\\Scripts\\hf.exe auth login\n"
            f"  .\\.venv-train\\Scripts\\python.exe -m finetune.pico.publish_hf --repo-id {repo_id}",
            file=sys.stderr,
        )
        sys.exit(2)

    from huggingface_hub import HfApi  # type: ignore

    token = os.environ.get("HF_TOKEN") or None
    api = HfApi(token=token)
    try:
        who = api.whoami()
    except Exception as exc:
        print(
            f"ERROR: Not authenticated with Hugging Face Hub ({exc}).\n"
            "Set $env:HF_TOKEN or run `.\\.venv-train\\Scripts\\hf.exe auth login`, then re-run:\n"
            f"  .\\.venv-train\\Scripts\\python.exe -m finetune.pico.publish_hf --repo-id {repo_id}",
            file=sys.stderr,
        )
        sys.exit(3)

    resolved_repo = repo_id
    if "/" not in resolved_repo:
        user_name = who.get("name") or "Mohilc"
        resolved_repo = f"{user_name}/{resolved_repo}"

    api.create_repo(repo_id=resolved_repo, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        folder_path=str(stage_dir),
        repo_id=resolved_repo,
        repo_type="model",
        commit_message="Upload IYAL Pico (86,912 params) FP32/INT8/INT4/.iyalm edge bundles & Model Card",
    )
    print(f"Uploaded to https://huggingface.co/{resolved_repo} ({commit_info})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage and publish IYAL Pico bundle to Hugging Face Hub")
    parser.add_argument("--stage-dir", type=Path, default=Path("dist/hf-iyal-pico"))
    parser.add_argument("--repo-id", type=str, default="iyal-pico", help="HF repo id (`user/iyal-pico` or `iyal-pico`)")
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--stage-only", action="store_true", help="Only build dist/hf-iyal-pico staging folder without uploading")
    args = parser.parse_args()

    files = stage_hf_bundle(args.stage_dir)
    print(f"[HF] Staged {len(files)} files cleanly into {args.stage_dir}:")
    for f in sorted(files, key=lambda x: x.name):
        print(f"  - {f.name} ({f.stat().st_size} B)")

    if args.stage_only:
        return
    upload_to_hf(args.stage_dir, args.repo_id, args.private)


if __name__ == "__main__":
    main()
