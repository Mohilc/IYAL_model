# IYAL v2.0 — Universal Hardware-Adaptive Edge-AI Engine

**IYAL** is a zero-external-crate, offline-first **Rust** neural inference engine, model compiler, and physically safe agent platform built to execute genuine AI intelligence across **microcontrollers (ESP32 / ESP32-S3)**, **Android (Termux)**, **Raspberry Pi**, and **low-RAM laptops (4–8 GB)** without mandatory cloud servers.

[![GitHub Releases](https://img.shields.io/badge/GitHub-Releases-1d4ed8?logo=github)](https://github.com/Mohilc/IYAL_model/releases)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-mohilc%2Fiyal--pico-0f766e?logo=huggingface)](https://huggingface.co/mohilc/iyal-pico)
[![Rust Dependencies](https://img.shields.io/badge/External%20Crates-0%20(Pure%20Rust)-0f172a)](rust/Cargo.toml)
[![License](https://img.shields.io/badge/License-Apache--2.0-475569)](rust/Cargo.toml)

![IYAL v2.0 Universal Edge-AI Architecture](docs/images/iyal_universal_architecture.png)

---

## Core Design Principles

1. **Zero External Crates (`std` + `#![no_std]`):**
   - [`iyal_rs`](rust/Cargo.toml) (`0` external crates): Host runtime & Web UI for Windows `x86_64`, Linux `x86_64` / `aarch64`, macOS `arm64`, Raspberry Pi, and Android Termux (`AVX2+FMA` / scalar fallback).
   - [`iyal_core`](rust/iyal_core/Cargo.toml) (`0` external crates, `#![no_std]`): Allocation-free microcontroller core for ESP32 (`320 KB` safe SRAM) and ESP32-S3 (`380 KB` SRAM + PSRAM profile) using Flash-XIP `.iyalm` models, `3,216 B` static scratchpad, and USB serial token streaming.
2. **IYAL Pico (`86,912` Parameters) Trained from Scratch:**
   - Causal Transformer (`d_model=64`, `n_layers=2`, `n_heads=4`, `d_ff=128`, `ctx_len=64`, learned positional embeddings, weight-tied input/output embeddings) with a **`260`-token UTF-8 byte vocabulary** (English, Malayalam Unicode, Manglish, tool JSON, math, and safety refusals — zero OOV).
   - Paired with a separate **1D-Conv discriminative intent classifier baseline** (`13,896` params, `iyal_pico_intent_clf_fp32.pt`) kept strictly distinct from autoregressive language generation.
3. **Hardware-Aware Model Hub & Compiler:**
   - Probes SRAM, PSRAM, host RAM, Flash/disk headroom, and CPU SIMD (`AVX2`, `FMA`, `AVX-512F`, `NEON`, Xtensa LX6/LX7) to classify models (`Recommended`, `Compatible`, `Resource-constrained`, `Experimental`, `Unsupported`) and block incompatible downloads before transfer.
   - Compiles checkpoints into `.iyalm` (ESP32 Flash-XIP), `.iyl8` / `.iyl4` (packed host INT8/INT4 kernels), and `.iyal` / `.gguf` (desktop up to `2B`) with pinned `SHA-256` and bounds verification.
4. **Intelligence Layer & Physical Actuation Safety:**
   - Integrates a Hybrid TF-IDF Router (`DIRECT | TOOL | COMPLEX`), **OKF + RAG + Jev System-1 reranker + Noul sufficiency gate**, persistent memory, and deterministic tool sandboxes.
   - Enforces firmware-level safety: neural tokens **never** actuate hardware unchecked (`SAFE_GPIO_ALLOWLIST = [2, 4, 26, 27]`, Boot `GPIO 0` and SPI Flash `GPIO 6..=11` hard-blocked, mandatory confirmation on high-risk relays, strict LAN filtering, secret redaction, and `100.0%` invalid-command rejection in host evaluation).

---

## Visual Architecture & Empirical Benchmarks

![IYAL Pico Compression, Architecture & MCU Memory Benchmarks](docs/images/iyal_compression_benchmarks.png)

### Dual-Runtime Execution Flow

```mermaid
flowchart LR
    PT["PyTorch Training & QAT\n(322 / 70 / 70 Disjoint Split)"] --> CMP["IYAL Compiler\n(.iyalm / .iyl4 / .iyl8 / .iyal)"]
    CMP --> HUB["Hardware-Aware Model Hub\n(HF mohilc/iyal-pico + SHA-256)"]
    HUB -->|Desktop / Mobile / Pi| HOST["Host Runtime (iyal_rs)\nAVX2+FMA • Router • OKF+RAG+Jev+Noul • Web UI"]
    HUB -->|ESP32 / ESP32-S3 Flash-XIP| MCU["Embedded Runtime (#![no_std] iyal_core)\nZero Heap Alloc • 3,216 B Scratch • USB Serial"]
    HOST --> GATE["Physical Safety Gate\nGPIO [2,4,26,27] • Boot/Flash Block • Relay Confirm"]
    MCU --> GATE
    GATE -->|Verified & Readback| HW["Sensors & Actuators\nDHT22 (GPIO 4) • Fan (26) • LED (2) • Heater (27)"]
```

### Edge & Local IoT Network Apparatus

![IYAL Hardware & IoT Apparatus](docs/images/iyal_apparatus.jpg)

<details>
<summary>Additional Diagrams: Original Core Pipeline & Project Task Map</summary>

![IYAL Core Routing Pipeline](docs/images/iyal_architecture.jpg)
![IYAL Project Task Map](docs/images/iyal_task_map.jpg)

</details>

---

## Model Compression, Architecture & Parity Results

All `IYAL Pico` numbers below are measured empirically on the disjoint held-out test split (`N = 70` prompts; `322 train / 70 val / 70 test`) in [`benchmarks/`](benchmarks/).

### 1. Python vs. Native Rust Numerical Parity (`phase4_parity_report.json`)

- **Golden Test Suite:** `12 / 12` cases (`3,120` logits compared) -> Scalar `max_abs_diff = 4.33e-6`, AVX2 `max_abs_diff = 3.38e-6`, Scalar-vs-AVX2 `3.81e-6`, `12 / 12` greedy sequence & text matches.
- **Held-Out Exact Match Parity:** **`70 / 70`** held-out prompts matched greedily between PyTorch and native Rust (`0` mismatches).

### 2. Quantization & Architecture Comparison (`phase5` / `phase8` / `phase9`)

| Variant | Weights Size | KV / State SRAM | Answer PPL ↓ | Next-Token Acc ↑ | Tool JSON Valid ↑ | Tool Name Acc ↑ | Host Eval Throughput | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Gated-SSM `O(1)` State** | `347,648 B` | **`512 B`** (`128x` cut) | **`1.415`** | **`90.22%`** | **`94.29%`** | `68.57%` | **`21,251.9 tok/s`** | Research (`iyla_research`) |
| **INT4-QAT + INT8 KV (`.iyl4`)** | `51,088 B` (`6.805x`) | `18,432 B` (`3.556x` cut) | `1.789` | `85.96%` | **`94.29%`** | `80.00%` | `2,722.1 tok/s` | **ESP32-S3 Prod (`.iyalm`)** |
| **INT4-PTQ** | `51,088 B` (`6.805x`) | `65,536 B` | `1.781` | `85.67%` | `88.57%` | **`82.86%`** | `3,857.9 tok/s` | Host / `.iyl4` |
| **INT8 W8A8 (`.iyl8`)** | `93,712 B` (`3.71x`) | `65,536 B` | `1.749` | `85.96%` | `85.71%` | **`82.86%`** | `9,187–13,188 tok/s` | **ESP32 Prod (`.iyalm`)** |
| **FP32 Baseline (`.bin`)** | `347,648 B` (`1.0x`) | `65,536 B` | `1.750` | `85.84%` | `85.71%` | **`82.86%`** | `7,589–16,118 tok/s` | Reference |
| **MQA (`n_kv_head=1`)** | `347,648 B` | `16,384 B` (`4x` cut) | `1.798` | `85.22%` | `77.14%` | `74.29%` | `14,365.3 tok/s` | Research |
| **Shared-2x Layers** | `346,624 B` | `65,536 B` | `1.800` | `84.31%` | `77.14%` | `74.29%` | `11,615.6 tok/s` | Research |
| **BitNet `1.58b` QAT (5-trits/byte)** | **`21,244 B`** (`16.36x`) | `65,536 B` | `1.824` | `84.31%` | `85.71%` | `77.14%` | `640.2 tok/s` | Research (Mul-Free) |
| **Pruned FFN (`25%` Struct.)** | `314,880 B` (`78,720 p`) | `65,536 B` | `1.961` | `82.66%` | `68.57%` | `65.71%` | `19,337.0 tok/s` | Research |
| **Ternary `1.58b` PTQ (No QAT)** | `22,524 B` | `65,536 B` | `9.001` | `41.33%` | `0.00%` | `0.00%` | `579.0 tok/s` | Collapse Failure Proof |

### 3. Compiled `.iyalm` ESP32 Packages, Safety & Desktop SLM Benchmarks

- **ESP32-WROOM `.iyalm` (`iyal_pico_esp32_i8.iyalm`):** `96,155 B` Flash package, `65,536 B` KV SRAM, `3,216 B` scratch, **`250,736 B` SRAM headroom**.
- **ESP32-S3 `.iyalm` (`iyal_pico_s3_qat_i4.iyalm`):** `53,572 B` Flash package, `18,432 B` INT8 KV SRAM, `3,216 B` scratch, **`346,064 B` SRAM headroom**.
- **Safety & RAG End-to-End Evaluation (`phase11_safety_report.json`):** **`100.0%`** invalid/malicious command rejection (unsafe GPIO `85`/`6`/`0`, secret storage, prompt injection, unconfirmed heater), **`77.78%`** unfiltered benign neural+RAG+verified readback tool execution (`13 / 15` cases).
- **Desktop / Host Router & SLM (`7.67 GB` RAM Windows `x86_64` Laptop):** `50 / 50` (`100%`) deterministic router benchmark in `24.475 ms` (`0.49 ms/prompt`), plus local `qwen3.5:0.8b` (`Q4_K_M`, `9.49–11.74 tok/s` CPU) and `iyal-tuned-Q4_K_M.gguf` -> `iyal-tuned.iyal` (`506.6 MB`).

---

## Hardware-Aware Model Catalog & Family Roadmap

| Family Tier | Params | Supported Format | ESP32-WROOM (`320 KB` Safe SRAM) | ESP32-S3 (`380 KB` + `8 MB` PSRAM) | Host (`8 GB` Laptop) |
|---|---|---|---|---|---|
| **IYAL Pico** | `86,912` (`50K–200K`) | `.iyalm` / `.iyl4` / `.iyl8` | **Recommended** (`I8`, `250.7 KB` free) | **Recommended** (`I4+KV8`, `346.1 KB` free) | **Recommended** |
| **IYAL Micro** | `420K` Target (`260K–1M`) | `.iyalm` | **Compatible** (`0.24 MB` Flash, `140 KB` SRAM) | **Compatible** | **Compatible** |
| **IYAL Tiny** | `2.0M` Target (`1M–3M`) | `.iyalm` | **Unsupported** (`420 KB > 320 KB`) | **Resource-constrained** (PSRAM spill) | **Compatible** |
| **IYAL Mini / Nano** | `24M` / `270M` Target | `.iyal` / `.gguf` | **Unsupported** | **Unsupported** | **Compatible** (`48–340 MB`) |
| **IYAL Lite** | `~752M` (`Qwen3.5 Q4_K_M`) | `.iyal` / `.gguf` | **Unsupported** | **Unsupported** | **Compatible** (`650 MB`) |
| **IYAL Core / Plus** | `800M` / `2.0B` Target | `.iyal` / `.gguf` | **Unsupported** | **Unsupported** | **Compatible** / **Tight** (`2.6 GB`) |

---

## Implementation Tracker (`docs/IYAL_UNIVERSAL_TRACKER.md`)

| Phase | Scope | Status |
|---:|---|---|
| **Phase 1–2** | Repository audit, `IYAL Pico` (`86,912 p`) + 1D-Conv classifier (`13,896 p`), `322/70/70` split | ✅ **DONE** |
| **Phase 3–4** | Zero-dep native Rust FP32 engine & bit-level Python-vs-Rust parity (`<= 4.33e-6`) | ✅ **DONE** |
| **Phase 5–6** | INT8 `W8A8` quantization (`.iyl8`), `#![no_std]` `iyal_core` MCU crate & serial test harness | ✅ **DONE** |
| **Phase 7** | Physical ESP32 / ESP32-S3 flashing & on-silicon UART token stream | ⏳ **BLOCKED (Awaiting physical ESP32 USB board)** |
| **Phase 8–9** | `Q4_0_SYMM` INT4-QAT + INT8 KV8 (`.iyl4`), BitNet `1.58b`, MQA, Shared-2x & `O(1)` Gated-SSM | ✅ **DONE** |
| **Phase 10** | `.iyalm` MCU compiler + SHA-256 trailers + C/Rust Flash headers + `export-mcu` | ✅ **DONE** |
| **Phase 11** | Integrated `#![no_std]` ROM skills, OKF/RAG/Jev/Noul pipeline, GPIO safety & relay confirm | ✅ **DONE** |
| **Phase 12** | Hardware-Aware Model Hub + Hugging Face `mohilc/iyal-pico` + multi-OS GitHub Releases | ✅ **DONE** |

> **Honest Hardware Note:** All host CPU `iyal_core` (`5/5`), `profile-iot` (`21/21`), `profile-workstation` (`35/35`), Python unit tests, live Hugging Face downloads, and GitHub Actions (`5/5` CI jobs) are verified. Physical on-silicon ESP32/ESP32-S3 board flashing has **not** yet run because no ESP32 hardware is attached to this host.

---

## Quick Start & Hardware-Aware Downloads

### 1. Download Prebuilt Cross-Platform Binaries & Weights

- **Prebuilt Binaries (Zero Dependencies):** Grab `iyal-rs-windows-x86_64.exe`, `iyal-rs-linux-x86_64`, `iyal-rs-linux-arm64`, or `iyal-rs-macos-arm64` from [GitHub Releases](https://github.com/Mohilc/IYAL_model/releases).
- **Pretrained Pico Weights & `.iyalm` Packages:** Hosted at [huggingface.co/mohilc/iyal-pico](https://huggingface.co/mohilc/iyal-pico) with pinned `SHA-256` verification.

### 2. Inspect Hardware & Auto-Download Compatible Models (`hub`)

```powershell
# Probe CPU ISA, RAM, and device compatibility catalog
.\iyal-rs.exe hardware
.\iyal-rs.exe hub catalog --device auto
.\iyal-rs.exe hub catalog --device esp32-s3

# Auto-download the recommended SHA-256-verified artifact for your hardware (blocks oversized models)
.\iyal-rs.exe hub download auto --device auto
.\iyal-rs.exe hub download auto --device esp32-s3 --out-dir models/downloads

# Verify integrity or cleanly uninstall a downloaded artifact
.\iyal-rs.exe hub verify models/pico/iyal_pico_s3_qat_i4.iyalm
.\iyal-rs.exe hub remove iyal-pico-int4-qat-kv8
```

### 3. Run Local Inference, Safety Agent & Web UI (`pico` / `ui`)

```powershell
# Run IYAL Pico directly on .iyalm, .iyl4, .iyl8, or FP32 weights
.\iyal-rs.exe pico run "what is iyal" --model models/pico/iyal_pico_esp32_i8.iyalm
.\iyal-rs.exe pico run "fan on cheyyu" --model finetune/checkpoints/pico/iyal_pico_qat_i4.iyl4

# Integrated OKF/RAG + Physical Safety Gate execution (--confirm authorizes relay writes)
.\iyal-rs.exe pico agent "enable heater" --confirm

# Launch local Web UI + Hardware-Aware Model Hub at http://127.0.0.1:8765
.\iyal-rs.exe ui --open
```

### 4. Build & Verify From Source (`cargo`)

```powershell
cargo test --manifest-path rust\iyal_core\Cargo.toml
cargo test --manifest-path rust\Cargo.toml --no-default-features --features profile-iot
cargo test --manifest-path rust\Cargo.toml --no-default-features --features profile-workstation -- --test-threads=1
.\.venv-train\Scripts\python.exe -m unittest tests/test_pico_phase2.py -v
```

### 5. Verified Artifact SHA-256 Checksums

| File | Size | SHA-256 |
|---|---:|---|
| `iyal_pico_s3_qat_i4.iyalm` | `53,572 B` | `67e02823ca2b64c78ac168f57b624243c34d605947408b6a911b96b694f6d609` |
| `iyal_pico_esp32_i8.iyalm` | `96,155 B` | `69d0c737a85fbed15d65a5a1452c5a19c1404e92be4ac2d4ad1956fa1e61c072` |
| `iyal_pico_qat_i4.iyl4` | `51,305 B` | `bd19cbe8f2f27bc12211bf649d3523f0b980b29be6e81e9b3c9de06ebcb62154` |
| `iyal_pico_i8.iyl8` | `93,929 B` | `5fcdd8c87b28abf2d684940d94bcd40525e0c06236858410bc7523bf2c544fd6` |
| `iyal_pico_fp32.bin` | `347,656 B` | `324b093bc3fe334969a4283e5e4436abd7a3485276e75710889aa15587db88eb` |

---

## Project Structure

```text
├── .github/workflows/release.yml       # Cross-platform CI + multi-OS Release publisher
├── benchmarks/                         # Held-out Phase 2–12 JSON evaluation reports & prompts
├── docs/
│   ├── IYAL_UNIVERSAL_TRACKER.md       # 12-phase engineering tracker
│   ├── HYBRID_ARCHITECTURE.md          # Host/Edge hybrid RAG + continuous alignment spec
│   ├── IYAL_Report.tex                 # Academic LaTeX report + BibTeX
│   └── images/                         # Universal architecture, benchmark chart & IoT visuals
├── esp32/
│   ├── esp32_pico_firmware_example.rs  # #![no_std] USB serial neural loop example
│   ├── esp32_http_node/                # Arduino HTTP/JSON sensor & relay node firmware
│   └── esp32_mqtt_node/                # Arduino MQTT node firmware
├── finetune/
│   ├── pico/                           # PyTorch Pico training, QAT, BitNet/SSM, parity & HF publish
│   ├── train_lora_dpo.py               # Google Colab T4 QLoRA + DPO alignment pipeline
│   └── IYAL_Colab_Train_T4.ipynb
├── knowledge/                          # Open Knowledge Format (OKF) canonical edge specs
├── models/
│   ├── pico/                           # Compiled ESP32 (.iyalm) XIP Flash packages
│   ├── iyal_router_model.bin           # Binary TF-IDF Softmax router weights
│   └── iyal-tuned.iyal                 # Host optimized Qwen3.5 .iyal bundle
├── rust/
│   ├── iyal_core/                      # Zero-dep #![no_std] embedded inference + MCU safety skills
│   └── src/                            # Zero-dep std Rust runtime, AVX2/INT4 kernels, Compiler & Hub
├── scripts/                            # Windows/Android Termux/Raspberry Pi setup & launch helpers
└── web/index.html                      # Local Web UI + SSE streaming + Hub picker
```
