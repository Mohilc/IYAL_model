# IYAL 2.0 — Native Pure-Rust Repository Audit & Gap Analysis

**Audit Date:** 2026-12-03  
**Workspace:** `W:\small llm`  
**Development Branch:** `feat/iyal-2-native` (branched from clean `main` at `d109421`)  
**Toolchain:** `rustc 1.100.1`, `cargo 1.100.1`, zero external Rust crates (`std` only)

---

## 1. Repository & Binary Inventory

- **Cargo Manifest:** `rust/Cargo.toml` defines `package.name = "iyal_rs"` and currently outputs only `[[bin]] name = "iyal-rs"` at `rust/target/release/iyal-rs.exe` (`1,125,376` bytes).
- **CLI Invocation Gap:** Invoking `iyal ...` in PowerShell fails (`CommandNotFoundException`) because neither `iyal.exe` nor a local `iyal.ps1` wrapper exists yet.
- **Rust Modules (`13` source files, `~5,338` lines, `0` crate dependencies):**
  - `main.rs` (`533` L): CLI argument parsing, unit & server integration tests (`5` suites).
  - `agent.rs` (`1191` L): `AgentEngine`, `BackendKind::{Mock, Symbolic, Ollama, LlamaServer}`, `try_symbolic_plan` FSM, ReAct loop, 50-prompt benchmark.
  - `hardware.rs` (`332` L): Win32 FFI / `/proc` RAM & core profiling, tiering, `list_model_catalog`.
  - `http.rs` (`928` L): Raw TCP HTTP/1.1 + SSE server, Ollama client, `/api/models`, `/api/models/pull`, `/api/chat/stream`.
  - `rag.rs` (`388` L): OKF YAML frontmatter parser (`parse_okf_document`), trigram+lexical RAG, `search_jev` logistic scorer + Noul sufficiency gate.
  - `router.rs` (`402` L): Two-stage rules + TF-IDF Softmax classifier (`models/iyal_router_model.bin`).
  - `trainer.rs` (`683` L): Stratified SFT/DPO/Router generator + Rust Softmax trainer.
  - `esp32.rs` (`240` L), `memory.rs` (`162` L), `math.rs` (`230` L), `schema.rs` (`172` L), `json.rs` (`333` L), `prompts.rs` (`64` L).
- **Non-Rust Assets:**
  - `web/index.html`: Glassmorphic SSE Web UI + model selector/downloader.
  - `models/`: `iyal_router_model.bin` (`465,098` B), `iyal_router_model.json` (`626,404` B), `iyal-tuned-Q4_K_M.gguf` (`534,701,696` B).
  - `knowledge/`: Canonical OKF Markdown bundle (`index.md`, `esp32_room1.md`, `iyal_runtime.md`).
  - `finetune/`: `IYAL_Colab_Train_T4.ipynb`, `train_lora_dpo.py` (Colab GPU QLoRA+DPO).
  - `esp32/`: HTTP/MQTT Arduino node sketches.
  - `benchmarks/prompts_50.json`, `docs/IYAL_Report.tex`.

---

## 2. Existing Capabilities vs. IYAL 2.0 Implementation Gaps

| Subsystem | Current Status | Gap / Missing for IYAL 2.0 |
| :--- | :--- | :--- |
| **CLI & Launcher** | Only `iyal-rs.exe` built; no `iyal` bin or `.ps1` launcher | Add `[[bin]] name = "iyal"`, `iyal.ps1`, opt-in `scripts/install_path.ps1`, `model` subcommands |
| **Native Model Discovery & GGUF Parser** | Scans `.gguf` filenames only; Ollama queried via HTTP `/api/tags` | Pure-`std` GGUF v2/v3 parser, tensor directory/metadata/tokenizer extraction, Ollama manifest discovery, JSON registry |
| **Tensor Math Engine** | None (only AST expression evaluator in `math.rs`) | Standalone `Tensor`, matvec/matmul, RMSNorm, Softmax, RoPE, SiLU, GELU, SwiGLU, runtime AVX2/FMA/AVX-512 kernels |
| **Quantization Engine** | None | `F16`/`BF16`/`Q8_0`/`Q4_0`/`Q4_K`/`Q6_K` block dequant & quantized dot products (`vec_dot_*`) + round-trip error metrics |
| **Native Tokenizer** | None (delegated to Ollama / llama-server) | Pure-Rust byte-level BPE tokenizer/detokenizer loaded from GGUF vocab/merges + streaming UTF-8 decoder |
| **Native Neural Inference** | Delegates LLM calls over HTTP (`Ollama`, `LlamaServer`) | Native Llama/TinyStories & Qwen3/Qwen3.5 forward pass, KV cache, recurrent/DeltaNet state, sampler, streaming |
| **Model Compiler & `.iyal` Format** | None | Hardware-aware execution/memory planner, weight prepacking, versioned `.iyal` v1 binary format (Portable + Optimized) |
| **Hardware Optimizer & CPU ISA** | RAM & core probing only (`GlobalMemoryStatusEx`) | Dynamic CPU ISA probing (`SSE2`, `AVX2`, `FMA`, `AVX-512`), 1/2/4-thread GEMV benchmarking, profile persistence |
| **Router / OKF / RAG / Jev / Noul / Memory / Safety** | Functional (`100%` `router-bench`, OKF YAML, `search_jev`, Noul gate, confirm modal) | Expand into dedicated modular capabilities, multi-type metadata/freshness/contradiction checks, native model UI controls |

---

## 3. Verified Baseline Metrics (Before IYAL 2.0 Changes)

- **Hardware Target:** HP 240 G8, Intel Core i3-1115G4 (`2` physical / `4` logical cores), `7.67 GB` usable RAM.
- **`cargo test --manifest-path rust\Cargo.toml`:** `5 passed; 0 failed`.
- **HybridRouter (`router-bench`):** `41/41` (`100.0%`), `148.71 µs/query`.
- **50-Prompt Bench (`tiny-symbolic-fsm`):** `50/50` (`100%`), `10.555 ms` total (`0.211 ms/prompt`).
- **50-Prompt Bench (`iyal-tuned` via Ollama):** `50/50` (`100%`), `37.61 s` total (`752.2 ms/prompt`), `~20–24 tok/s` direct generation.
