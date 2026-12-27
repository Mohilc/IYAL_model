# IYAL Universal Lightweight AI Engine — Audit & 12-Phase Tracker

> **Last Updated:** 2026-12-09 (Phase 1 Completed & Validated)  
> **Research Philosophy:** Minimum parameters. Minimum memory. Minimum energy. Maximum useful intelligence.  
> **Reference Baseline:** Git `main` (`89f31c4` + Phase 1 UMM/RAG fixes) | Host: Intel Core i3-1115G4 (`2C/4T`), `7.67 GB` RAM (`0.60–0.86 GB` free during audit), Windows `x86_64`, ISA `SSE2, AVX2, FMA, AVX-512F`.

---

## 1. Repository Audit Summary (Phase 1)

### 1.1 Implemented Baseline (`rust/src/`, `28` files, `17,363` LOC)
| Subsystem | Files | Verified Capabilities |
|---|---|---|
| Core Runtime & CLI | `lib.rs`, `agent.rs`, `prompts.rs`, `json.rs`, `math.rs`, `schema.rs`, `bin/iyal.rs`, `bin/iyal-rs.rs` | Zero-external-crate `std` workspace (`cargo tree` = `iyal_rs v0.1.0`), 4 Cargo feature profiles (`profile-iot`, `profile-mobile`, `profile-laptop`, `profile-workstation`), `release-compact` (`opt-level="z"`), ReAct + deterministic symbolic planner (`Calculate`, `OKF+Jev`, `ESP32`), streaming CLI/SSE callbacks. |
| Native Inference & Quantization | `inference/mod.rs`, `quantization/mod.rs`, `tensor/mod.rs`, `tokenizer/mod.rs` | `Llama`, `Qwen2`, `Qwen3`, and `Qwen35` (hybrid Gated DeltaNet + Partial RoPE) runtime; GGML kernels for `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, `Q6_K`; runtime `AVX2+FMA` and scalar dispatch + worker threadpool; Byte-Level BPE & UTF-8 stream decoder (`Malayalam` tested). |
| Model Compiler & Manager | `compiler/mod.rs`, `model/mod.rs`, `model/gguf.rs`, `model/discovery.rs`, `hardware.rs` | GGUF v2/v3 parser, `.iyal` v1 binary compiler (`IYAL` magic, FNV-1a 64-bit checksum, aligned tensors), local GGUF/Ollama/HF discovery, `model_registry.json`, host RAM/core/ISA probing & 4-tier selection (`tiny`, `mobile_pi`, `laptop_8gb`, `workstation_16gb`). |
| Intelligence, Memory & Safety | `router.rs`, `trainer.rs`, `rag.rs`, `retrieval.rs`, `evaluator.rs`, `memory.rs`, `umm.rs`, `safety.rs`, `alignment.rs` | `IYALR1` binary sparse TF-IDF Softmax router (`14,364` B), OKF frontmatter parser + Jev logistic reranker + Noul contradiction gate, page-backed `iyal_rag_pages.bin` offload, confidence-gated web retrieval, 1-step self-evaluator/corrector, secret/SSTI/template/SHA-256 audits, `SFT`/`DPO`/`Router` JSONL dataset generator. |
| Peripheral Bridge & Web UI | `esp32.rs`, `http.rs`, `web/index.html`, `esp32/*.ino` | LAN-only HTTP & offline MQTT bridge (`X-Edge-Token`, confirmation gate on high-risk actuators), Arduino HTTP/MQTT peripheral sketches (`esp32_http_node.ino`, `esp32_mqtt_node.ino`), embedded Web UI server. |

### 1.2 Observed Data, Models & Environment Inventory
- **Models (`models/`):** `iyal-tuned-Q4_K_M.gguf` (`534,701,696` B), `iyal-tuned.iyal` (`531,247,176` B), `iyal_router_model.bin` (`14,364` B), `iyal_router_model.json` (`58,161` B).
- **Datasets (`finetune/data/`):** `router` (`203` train / `29` val / `42` test), `sft` (`86` / `13` / `16`), `dpo` (`63` / `10` / `13`).
- **Knowledge (`knowledge/`):** `index.md`, `esp32_room1.md`, `iyal_runtime.md`.
- **Benchmarks (`benchmarks/`):** `prompts_50.json` (`50` prompts), `router_eval_report_rust.json`.
- **Rust Toolchain:** `rustc 1.100.1`, `cargo 1.100.1`, only `x86_64-pc-windows-gnu` installed (`cargo-fmt` absent; no `xtensa`/`riscv32` ESP32 targets, `espup`, `cargo-espflash`, or `idf.py`; 0 connected COM ports).
- **Python Environment Blocker (Phase 2 Prerequisite):** Checked all 4 installed Python interpreters (`pythoncore-3.14-64`, `Python312`, `uv cpython-3.12.14`, `uv cpython-3.11.16`). **None** have `torch`, `numpy`, `transformers`, `datasets`, `peft`, `trl`, or `pytest` installed. Installation requires explicit user authorization.

---

## 2. Issues & Bottlenecks Identified

| ID | Severity | Component | Finding & Status |
|---|---|---|---|
| **B1** | High (Fixed) | `rust/src/umm.rs` (`L152`, `L217`) | **Silent Native Demotion Under Low RAM:** When host free RAM fell below `800 MB` (`MemoryPressure::Critical`), `prepare_turn` and `reclaim_after_task` silently overwrote explicit `BackendKind::Native` to `BackendKind::Symbolic`, failing `test_native_transformer_and_iyal_compiler_end_to_end`. **Fixed in Phase 1** (restricted silent demotion to external `Ollama \| LlamaServer` runtimes only). |
| **B2** | High (Fixed) | `rust/src/rag.rs` (`search_jev_with_threshold`) | **RAG/Noul Blindness on Pruned Memory:** After `umm` paged chunk text out to `iyal_rag_pages.bin`, `search_jev_with_threshold` filtered `!chunk.content.is_empty()`, hiding all paged chunks and breaking Noul contradiction detection (`test_phase2_noul_contradiction_and_memory_safety`). **Fixed in Phase 1** by scoring paged chunks via in-RAM `tokens`/`simhash`/metadata and lazily rehydrating top-`k` snippets from disk. |
| **B3** | High (Open) | `rust/src/inference/mod.rs` | **Eager Heap Allocation:** All model tensors allocate into `Vec` on RAM (`1,023.9 ms` cold load, `~565.55 MB` RAM for `iyal-tuned.iyal`). No `mmap` or Flash/XIP streaming exists yet, preventing execution inside 320–520 KB SRAM microcontrollers. |
| **B4** | High (Open) | `inference/`, `finetune/`, `quantization/` | **No Scratch Byte-Level Transformer or Training Loop:** Existing runtime loads BPE `Llama`/`Qwen` checkpoints (`248,320` vocab) rather than an experimental tiny byte Transformer (`256 + specials` vocab, `d=64`, `L=2`, `H=4`, `ff=128`, `ctx=64`, learned positional embeddings, tied embeddings). Lacks PyTorch training, QAT, INT4 dense packing, structured pruning, weight sharing, and 1.58-bit ternary ops. |
| **B5** | High (Open) | Workspace & `esp32/` | **No `no_std` Core or Physical ESP32 Firmware:** `rust/src` depends heavily on `std` (heap, threads, `std::fs`). `esp32/` contains only Wi-Fi HTTP/MQTT peripheral sketches. Missing `#![no_std]` core crate, static activation buffers, Flash-backed weights, PSRAM profiles, ESP32 vs ESP32-S3 hardware profiles, stack/watchdog safety, and compact `.iyalm` format. |
| **B6** | Medium (Open) | `model/mod.rs` (`L142–146`), `hardware.rs`, `finetune/data/` | **Stale Metadata & Narrow Catalog/Eval Taxonomy:** `classify_ram_compatibility` still outputs a stale `"native Gated DeltaNet runtime pending Phase 6b"` note for `qwen35` despite live native inference working (`11.12 tok/s`). `finetune/data/` and `hardware.rs` need Malayalam/transliterated Malayalam/refusal/device evaluation splits and MCU+host `Recommended / Compatible / Resource-constrained / Experimental / Unsupported` classification. |

---

## 3. Phase 1 Measured Baseline (Post-Fix Verified)

All checks below ran **after** the Phase 1 edits on `2026-12-09`:

- **Dependency Graph:** `cargo tree --manifest-path rust\Cargo.toml` → `0` external crates (`iyal_rs v0.1.0`).
- **Cargo Unit & Integration Tests:**
  - `profile-iot`: `6 passed; 0 failed` (`0.01s`)
  - `profile-mobile`: `10 passed; 0 failed` (`0.17s`)
  - `profile-laptop`: `18 passed; 0 failed` (`7.19s`)
  - `profile-workstation` (default): `20 passed; 0 failed` (`27.80s`) — includes new regression test `test_umm_preserves_native_backend_and_searches_pruned_rag`.
- **Release Binary:** `rust/target/release/iyal.exe` = `1,716,736` bytes.
- **Router Benchmark (`router-bench`):** `42/42` (`100.0%`), `149.5 us` total (`3.56 us/query`).
- **Symbolic Deterministic Run (`--backend symbolic run "Calculate 12 * 12"`):** `eval=93/100 verified=true corr=0`, `ttft=0.9 ms`, `2.1 ms` total.
- **Mock 50-Prompt Harness (`--backend mock bench`):** `50/50` (`100%`), `18.382 ms` total (`0.368 ms/prompt`).
- **Native Model Verification (`model verify models\iyal-tuned.iyal`):** `verified` (`qwen35`, `284` tensors, FNV-1a checksum `0x19907be24b267dab`).
- **Native CPU Inference (`model benchmark models\iyal-tuned.iyal`):** Cold load `1023.9 ms`, generated `16` tokens in `1438.8 ms` (`11.12 tok/s` native Qwen3.5 Gated DeltaNet on `i3-1115G4` CPU).
- **Security Audit (`security`):** `status: "clean"`, SHA-256 and template/bounds checks clean on both `.iyal` and `.gguf`.

---

## 4. 12-Phase Implementation Roadmap & Progress Tracker

| Phase | Title | Status | Key Deliverables & Validation Gate |
|---|---|---|---|
| **1** | **Repository audit and baseline preservation** | `[x] DONE` | Audit all 28 Rust files, datasets, models, ESP32 sketches & skill specs; fix silent Native->Symbolic UMM demotion (`B1`) & pruned-RAG Noul blindness (`B2`); pass all 4 Cargo profiles (`6/6`, `10/10`, `18/18`, `20/20`) + live native/CLI benchmarks; create this tracker. |
| **2** | **Train first tiny Transformer & intent classifier** | `[x] DONE` | Installed `torch==2.16.0+cpu` + `numpy==2.5.5` in `.venv-train` + `vc_redist.x64`; built `TinyByteTransformer` (`260` byte vocab, `d=64, L=2, H=4, ff=128, ctx=64`, tied & learned pos emb = `86,912` unique FP32 params / `347,648` B) & separate discriminative `TinyIntentClassifier` (`13,896` params / `55,584` B); leak-free `322/70/70` splits (`finetune/data/pico/`); held-out test: LM `tok_acc=85.84%`, `ans_ppl=1.75`, `tool_json_valid=85.71%`, `tool_acc=82.86%`, `773.6 tok/s`; Classifier `acc=75.71%`, `macro_f1=0.6841`; exported `iyal_pico_fp32.bin/.json` & `parity_vectors.json`. |
| **3** | **Implement native Rust FP32 inference** | `[ ] PENDING` | Implement clean portable FP32 byte-level Transformer forward pass + causal KV cache + greedy/temperature sampling in zero-dep Rust. |
| **4** | **Validate Python vs Rust numerical parity** | `[ ] PENDING` | Assert tensor/logit max-abs diff & argmax/token parity across prompts between PyTorch FP32 reference and native Rust FP32 engine. |
| **5** | **Implement INT8 quantization** | `[ ] PENDING` | Implement symmetric per-row/channel INT8 weight quantization + integer dot-product accumulation; benchmark RAM savings, speed & accuracy retention vs FP32. |
| **6** | **Develop ESP32 `no_std` runtime** | `[ ] PENDING` | Extract `#![no_std]` core crate (`iyal-core`) with zero heap allocation in the inference loop, static activation buffers, flash-backed weight views, separate `ESP32` vs `ESP32-S3` (PSRAM) profiles, stack/watchdog guards, and USB serial REPL. (**No hardware flashing without authorization.**) |
| **7** | **Demonstrate genuine physical-device inference** | `[ ] PENDING` | Authorized compile/flash onto ESP32 / ESP32-S3; serial prompt input -> on-chip token generation (no host/cloud/Wi-Fi inference); capture real SRAM/PSRAM/Flash/TTFT/tok-s telemetry. |
| **8** | **Implement INT4 and memory optimizations** | `[ ] PENDING` | Packed INT4/block-wise kernels, activation buffer aliasing/arena reuse, KV compression, QAT vs PTQ comparison on held-out tasks. |
| **9** | **Investigate ternary networks & advanced architectures** | `[ ] PENDING` | Experimental 1.58-bit BitNet `{-1, 0, +1}` kernels, structured pruning, weight sharing, MQA/GQA, RNN/SSM, Per-Layer & flash-backed embeddings under matched RAM/Flash budgets. |
| **10** | **Build embedded model compiler** | `[ ] PENDING` | End-to-end compiler pipeline (`validate -> hardware profile -> quantize -> pack -> static memory plan -> export -> verify -> deploy`) producing `.iyalm` (embedded), `.iyal` (desktop/mobile), and GGUF metadata parity. |
| **11** | **Integrate Skills, knowledge, memory & safe tools** | `[ ] PENDING` | Desktop full stack (Skill Engine, OKF, Jev, Noul, persistent memory, ReAct, confirmation gates) + compact MCU deterministic schemas/skills & firmware-enforced GPIO/sensor safety. |
| **12** | **Build universal hardware-aware model hub** | `[ ] PENDING` | Automatic + manual MCU/desktop hardware profiler (`Recommended / Compatible / Resource-constrained / Experimental / Unsupported`), local model catalog for Pico/Micro/Tiny/Mini/Nano/Lite/Core/Plus, license & SHA-256 integrity enforcement, benchmark suite. |
