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

**IYAL Pico** is an ultra-lightweight, zero-external-crate neural engine and `86,912`-parameter byte-level autoregressive model trained from scratch for offline edge hardware, including standard **ESP32 (`520 KB` total / `320 KB` safe SRAM)** and **ESP32-S3 (`380 KB` SRAM + `8 MB` PSRAM profile)**, as well as Windows/Linux/ARM64/macOS/Android hosts.

- **GitHub Source & Prebuilt Multi-OS Releases (`iyal_rs` + `#![no_std]` `iyal_core`):** https://github.com/Mohilc/IYAL_model/releases
- **Vocab & Tokenizer:** `260` UTF-8 byte tokens + `<pad>/<bos>/<eos>/<unk>` (zero OOV on English, Malayalam Unicode, and Manglish).
- **Architecture:** `d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, `ctx_len=64`, causal attention, learned positional embeddings, weight-tied input/output embeddings.
- **Companion Intent Classifier Baseline:** Separate `13,896`-parameter 1D-Conv classifier (`iyal_pico_intent_clf_fp32.pt`) kept strictly distinct from generative text modeling.

![IYAL v2.0 Universal Edge-AI Architecture](images/iyal_universal_architecture.png)

![IYAL Pico Compression, Architecture & MCU Memory Benchmarks](images/iyal_compression_benchmarks.png)

## System Architecture

```mermaid
flowchart LR
    PT["PyTorch Training & QAT\n(322 / 70 / 70 Disjoint Split)"] --> CMP["IYAL Compiler\n(.iyalm / .iyl4 / .iyl8 / .iyal)"]
    CMP --> HUB["Hardware-Aware Model Hub\n(HF mohilc/iyal-pico + SHA-256)"]
    HUB -->|Desktop / Mobile / Pi| HOST["Host Runtime (iyal_rs)\nAVX2+FMA • Router • OKF+RAG+Jev+Noul"]
    HUB -->|ESP32 / ESP32-S3 Flash-XIP| MCU["Embedded Runtime (#![no_std] iyal_core)\nZero Heap Alloc • 3,216 B Scratch • USB Serial"]
    HOST --> GATE["Physical Safety Gate\nGPIO [2,4,26,27] • Boot/Flash Block • Confirm"]
    MCU --> GATE
```

![IYAL Hardware & IoT Apparatus](images/iyal_apparatus.jpg)

## Measured Results on Held-Out Split (`N=70`, Disjoint `322/70/70`)

| Variant | Weights Size | KV / State SRAM | Answer PPL ↓ | Next-Token Acc ↑ | Tool JSON Valid ↑ | Tool Name Acc ↑ | Host Eval Speed | Target / Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gated-SSM `O(1)` State** | `347,648 B` | **`512 B` (`128x` less)** | **`1.415`** | **`90.22%`** | **`94.29%`** | `68.57%` | **`21,251.9 tok/s`** | Research (`iyla_research`) |
| **INT4-QAT + INT8 KV (`.iyl4`)** | `51,088 B` (`6.805x`) | `18,432 B` (`3.556x`) | `1.789` | `85.96%` | **`94.29%`** | `80.00%` | `2,722.1 tok/s` | **ESP32-S3 Prod (`iyal_pico_s3_qat_i4.iyalm`)** |
| **INT4-PTQ** | `51,088 B` (`6.805x`) | `65,536 B` | `1.781` | `85.67%` | `88.57%` | **`82.86%`** | `3,857.9 tok/s` | Host `.iyl4` |
| **INT8 W8A8 (`.iyl8`)** | `93,712 B` (`3.71x`) | `65,536 B` | `1.749` | `85.96%` | `85.71%` | **`82.86%`** | `9,187–13,188 tok/s` | **ESP32 Prod (`iyal_pico_esp32_i8.iyalm`)** |
| **FP32 Baseline (`.bin`)** | `347,648 B` (`1.0x`) | `65,536 B` | `1.750` | `85.84%` | `85.71%` | **`82.86%`** | `7,589–16,118 tok/s` | Reference Parity (`<= 4.33e-6`) |
| **BitNet `1.58b` QAT (5-trits/byte)** | **`21,244 B` (`16.36x`)** | `65,536 B` | `1.824` | `84.31%` | `85.71%` | `77.14%` | `640.2 tok/s` | Research (Mul-Free) |
| **Ternary `1.58b` PTQ (No QAT)** | `22,524 B` | `65,536 B` | `9.001` | `41.33%` | `0.00%` | `0.00%` | `579.0 tok/s` | Collapse Failure Proof |

- **PyTorch vs. Rust Numerical Parity (`phase4_parity_report.json`):** `12/12` golden cases (`max_abs_diff = 4.33e-6` scalar, `3.38e-6` AVX2) and **`70/70`** held-out greedy exact matches (`0` mismatches).
- **Physical Actuation Safety (`phase11_safety_report.json`):** **`100.0%`** invalid/malicious command rejection (`GPIO 85/6/0`, secret leakage, prompt injection) and `77.78%` benign tool readback execution (`13/15` cases).

## Files Included & Verified SHA-256

- `iyal_pico_esp32_i8.iyalm` (`96,155 B`, SHA-256 `69d0c737a85fbed15d65a5a1452c5a19c1404e92be4ac2d4ad1956fa1e61c072`): ESP32 Flash-XIP package (`250,736 B` SRAM headroom).
- `iyal_pico_s3_qat_i4.iyalm` (`53,572 B`, SHA-256 `67e02823ca2b64c78ac168f57b624243c34d605947408b6a911b96b694f6d609`): ESP32-S3 INT4-QAT + INT8 KV package (`346,064 B` SRAM headroom).
- `iyal_pico_i8.iyl8` (`93,929 B`, SHA-256 `5fcdd8c87b28abf2d684940d94bcd40525e0c06236858410bc7523bf2c544fd6`) & `iyal_pico_qat_i4.iyl4` (`51,305 B`, SHA-256 `bd19cbe8f2f27bc12211bf649d3523f0b980b29be6e81e9b3c9de06ebcb62154`).
- `iyal_pico_fp32.bin` (`347,656 B`, SHA-256 `324b093bc3fe334969a4283e5e4436abd7a3485276e75710889aa15587db88eb`), `iyal_pico_fp32.json`, `iyal_pico_fp32.pt`.
- `iyal_pico_intent_clf_fp32.pt`: Discriminative 1D-Conv intent classifier baseline (`13,896` params).
- `parity_vectors.json`, `hardware_matrix.json`, `SHA256SUMS.txt`, and `images/` architecture & benchmark diagrams.

## Quick Run (Hardware-Aware Hub & Zero-Dependency `iyal-rs`)

```bash
# Detect hardware and download the compatible SHA-256-verified artifact automatically
./iyal-rs hub catalog --device auto
./iyal-rs hub download auto --device esp32-s3

# Verify and execute locally on .iyalm, .iyl4, or .iyl8
./iyal-rs hub verify iyal_pico_esp32_i8.iyalm
./iyal-rs pico run "fan on cheyyu" --model iyal_pico_s3_qat_i4.iyalm
./iyal-rs pico run "what is iyal" --model iyal_pico_i8.iyl8
```

## Hardware Notice

All host CPU Rust (`iyal_core` `5/5`, `profile-iot` `21/21`, `profile-workstation` `35/35`), parity, CI (`5/5` OS jobs), and safety evaluations are empirically verified on host hardware. Physical flashing and UART execution on live ESP32/ESP32-S3 silicon remain pending physical board attachment.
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

    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    image_sources = [
        Path("docs/images/iyal_universal_architecture.png"),
        Path("docs/images/iyal_compression_benchmarks.png"),
        Path("docs/images/iyal_apparatus.jpg"),
        Path("docs/images/iyal_architecture.jpg"),
        Path("docs/images/iyal_task_map.jpg"),
    ]
    for img_src in image_sources:
        if not img_src.is_file():
            raise FileNotFoundError(f"Required diagram image missing: {img_src}")
        img_dst = images_dir / img_src.name
        shutil.copy2(img_src, img_dst)
        copied.append(img_dst)

    readme = out_dir / "README.md"
    readme.write_text(HF_MODEL_CARD, encoding="utf-8")
    copied.append(readme)

    sums = [
        f"{sha256_file(p)}  {p.relative_to(out_dir).as_posix()}"
        for p in sorted(copied, key=lambda x: x.relative_to(out_dir).as_posix())
    ]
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

    # Disable hf-xet chunker to avoid Windows upload stalls over HTTPS
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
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
        commit_message="Update IYAL Pico (86,912 params) Model Card with architecture diagrams, benchmarks & hub quickstart",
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
    for f in sorted(files, key=lambda x: x.relative_to(args.stage_dir).as_posix()):
        rel = f.relative_to(args.stage_dir).as_posix()
        print(f"  - {rel} ({f.stat().st_size} B)")

    if args.stage_only:
        return
    upload_to_hf(args.stage_dir, args.repo_id, args.private)


if __name__ == "__main__":
    main()
