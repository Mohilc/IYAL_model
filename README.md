# IYAL — Pure-Rust Zero-Lag On-Device LLM & Edge ReAct Agent

**IYAL** is a zero-dependency **Rust (`iyal-rs`)** on-device AI assistant, RAG knowledge engine, and tool-calling ReAct agent built for **low-RAM laptops (4–8 GB), phones (Termux), Raspberry Pi, and ESP32 IoT nodes**—paired with a glassmorphic Web UI and a Google Colab T4 QLoRA + DPO fine-tuning pipeline.

![IYAL System Architecture](docs/images/iyal_architecture.jpg)

---

## Key Capabilities

- **Zero-Dependency Pure-Rust Core (`0` external crates):** Compiled standalone binary (`iyal-rs.exe`) written entirely in `std` Rust (`rust/src/`), delivering sub-millisecond routing, JSON parsing, AST math evaluation, and HTTP/SSE serving.
- **Hardware-Aware Model Selector & Live Downloader:** Probes host RAM and physical CPU cores natively (`hardware.rs`) to classify models (`optimal`, `tight`, `heavy`), hides oversized models by default, streams live Ollama downloads (`/api/models/pull` SSE), and auto-discovers local `.gguf` files in `models/`.
- **OKF + RAG + Jev-Style System-1 Pipeline (`rag.rs`):** Combines **Open Knowledge Format (OKF)** Markdown + YAML frontmatter (`knowledge/`) with hybrid trigram/lexical **RAG** and a calibrated logistic **System-1 reranker & sufficiency gate** (`search_jev`) so small models receive compact, pre-verified context instead of noisy chunks.
- **Hybrid Two-Stage Router (`router.rs`, `trainer.rs`):** Stage 1 deterministic rules + Stage 2 TF-IDF Softmax classifier (`models/iyal_router_model.bin`) classify queries into `DIRECT`, `TOOL`, or `COMPLEX`.
- **Constrained Decoding (`schema.rs`):** Enforces strict JSON Schema (`"format": "json"` on Ollama) and GBNF grammar (`llama-server`) at `temperature = 0`.
- **6-Tool ReAct Loop & Human-in-the-Loop IoT Safety (`esp32.rs`):** Supports `calculator` (safe AST math), `datetime_now`, `search_notes`, `web_search` (offline-gated), `memory_store`, and `esp32_control` (with mandatory confirmation before actuating physical relays like heaters or fans).

---

## System Architecture

```mermaid
flowchart LR
    UI["Web UI (SSE) / CLI"] --> Router["Hybrid TF-IDF Router (DIRECT | TOOL | COMPLEX)"]
    Router -->|System-1 Gate| Jev["OKF + RAG + Jev Reranker (confidence >= 0.56)"]
    Jev --> Prompt["Compact Verified Prompt + JSON Schema"]
    Router --> Tools["Tool Sandbox (AST Math | Memory | Web | ESP32 Safety Gate)"]
    Prompt --> Backend["Local LLM Backend: Ollama / llama-server / Mock"]
    Backend <--> Tools
    Tools -->|LAN HTTP / MQTT| ESP["ESP32 Room1 Node (DHT22 + Relays)"]
```

### Hardware & Local Network Apparatus

![IYAL Hardware & IoT Apparatus](docs/images/iyal_apparatus.jpg)

---

## OKF + RAG + Jev Knowledge Layer

IYAL structures canonical edge knowledge inside [`knowledge/`](knowledge/index.md) using **Open Knowledge Format (OKF)** Markdown files with YAML frontmatter:

```markdown
---
type: hardware
title: ESP32 Room1 Wiring & Relays
tags: [esp32, room1, gpio, fan, dht22]
trust: canonical
---
```

1. **OKF Ingestion (`parse_okf_document`):** Strips raw YAML headers before chunking, indexing `type`, `title`, `tags`, and `trust` metadata cleanly.
2. **Jev-Style System-1 Reranking (`search_jev`):** Scores candidates with lexical recall, trigram cosine similarity, tag/title match, and canonical trust priors into a calibrated probability `p ∈ (0, 1)`.
3. **Sufficiency Gate (`Noul`):** Drops low-confidence noise (`< 0.45`) and injects `[OKF+Jev Verified Context]` into the prompt only when `confidence >= 0.56`, saving an entire tool round-trip on small CPU models.

---

## System-Aware Model Catalog

`GET /api/models` inspects detected system RAM and installed Ollama/GGUF models so users only download models suited to their hardware:

| Model Tag | Approx. Size | Min Total RAM | Role | Host Fit (`7.67 GB` Laptop) |
| :--- | :---: | :---: | :--- | :--- |
| `qwen3:0.6b` | `0.55 GB` | `1.5 GB` | Fastest CPU chat & simple tools | `optimal` (Fits) |
| `qwen3.5:0.8b` | `1.23 GB` | `2.0 GB` | Balanced on-device chat & tool calling | `optimal` (Recommended) |
| `minicpm5:1b` | `1.00 GB` | `3.0 GB` | Compact native tool calling & long context | `tight` (Fits) |
| `lfm2.5:2.6b` | `1.90 GB` | `6.0 GB` | Strong multi-step agent (`>2.5 GB` free RAM) | `tight` (Fits) |
| `qwen3.5:2b` | `2.20 GB` | `6.0 GB` | Stronger reasoning & JSON accuracy | `tight` (Fits) |
| `qwen3.5:4b` | `3.40 GB` | `10.0 GB` | High-accuracy reasoning + tool workflows | `heavy` (Hidden by default) |
| `qwen3.5:9b` | `6.60 GB` | `16.0 GB` | Heavy desktop reasoning | `heavy` (Hidden by default) |

---

## Measured Performance

Measured on **Windows `x86_64`** (`2` physical / `4` logical CPU cores, `7.67 GB` RAM, `~1.1 GB` free, CPU-only):

- **Pure-Rust 50-Prompt Deterministic Benchmark (`iyal-rs.exe bench`):**
  - **`50 / 50` passed (`100%`)**, **`100%` strict JSON**, **`24.475 ms` total (`0.49 ms/prompt`)** in `rust-mock` mode.
- **Rust Unit & Live HTTP/SSE Tests (`cargo test`):** **`4 / 4` passed** (`0` warnings, `0` failures).
- **Live `qwen3.5:0.8b` via Ollama (`127.0.0.1:11434`, stock base weights):**
  - **Generation Speed:** **`9.49 – 11.74 tok/s`** on CPU.
  - **Direct Chat:** `2.84 s` TTFT / `5.37 s` total (`9.53 tok/s`).
  - **Explicit Math Tool (`(245 * 18) + 912`):** `10.98 s` TTFT / `17.70 s` total (`10.59 tok/s`, returned `5322`).
  - **Explicit ESP32 Read:** `1.82 s` TTFT / `10.08 s` total (`9.59 tok/s`, read `32.4°C`).
  - **OKF + Jev Single-Pass Query (`"Which GPIO pin controls the room1 cooling fan relay?"`):** Answered `GPIO 26` accurately in 1 pass (`tools=0`, `11.74 tok/s`) via pre-verified OKF injection.
  - *Note:* Untuned stock `0.8B` weights missed implicit memory writes and 2-step chaining in live spot checks; fine-tuning via the Colab T4 QLoRA + DPO notebook targets those multi-step flows.

---

## Quick Start

### 1. Build & Test (Pure Rust — Zero External Crates)

```powershell
cargo test --manifest-path rust\Cargo.toml
cargo build --release --manifest-path rust\Cargo.toml
```

### 2. CLI Wrapper & Native `.iyal` Model Manager

```powershell
# Invoke from repository root via safe launcher (or install optionally via scripts\install_path.ps1)
.\iyal.ps1 --help
.\iyal.ps1 hardware

# Discover local GGUFs, verified Ollama blobs & HF caches, then import, optimize, and compile to .iyal
.\iyal.ps1 model discover
.\iyal.ps1 model import models/iyal-tuned-Q4_K_M.gguf
.\iyal.ps1 model optimize iyal-tuned-Q4_K_M --auto
.\iyal.ps1 model convert iyal-tuned-Q4_K_M --output models/iyal-tuned.iyal --profile optimized
.\iyal.ps1 model verify models/iyal-tuned.iyal
```

### 3. Launch Web UI & Agent CLI

```powershell
# Launch Web UI with Native .iyal / Ollama / Symbolic support
.\iyal.ps1 --backend ollama --model qwen3.5:0.8b ui --open
```

### 4. Agent Modes

```powershell
# Single query with trace
.\rust\target\release\iyal-rs.exe --backend ollama --model qwen3.5:0.8b run "Read room1 temperature sensor." --trace

# Interactive terminal chat
.\rust\target\release\iyal-rs.exe --backend ollama --model qwen3.5:0.8b chat

# Ingest custom notes/docs into local OKF + RAG store
.\rust\target\release\iyal-rs.exe ingest knowledge

# Generate stratified SFT/DPO datasets, train TF-IDF router, and run 50-prompt bench
.\rust\target\release\iyal-rs.exe gen-data
.\rust\target\release\iyal-rs.exe train-router
.\rust\target\release\iyal-rs.exe bench
```

---

## Web UI & HTTP/SSE Endpoints

Served by [`http.rs`](rust/src/http.rs) and [`web/index.html`](web/index.html) (default `http://127.0.0.1:8765`):

| Endpoint | Method | Purpose |
| :--- | :---: | :--- |
| `/api/health` | `GET` | Liveness check |
| `/api/status` | `GET` | Hardware profile, active backend/model, memory facts, RAG count, Room1 state |
| `/api/models` | `GET` | Hardware-filtered model catalog, Ollama installed tags, and `models/*.gguf` scan |
| `/api/native/models` | `GET` | CPU ISA features, native registry (`model_registry.json`), and local/Ollama/HF discovery |
| `/api/native/import` | `POST` | Validate and register a local `.gguf` or `.iyal` model without copying weights |
| `/api/native/optimize` | `POST` | Run live `1/2/4`-thread Scalar vs `AVX2+FMA` GEMV auto-optimization |
| `/api/native/convert` | `POST` | Compile `.gguf` to verified `.iyal` v1 binary (`FNV1a-64` checksum) |
| `/api/models/select` | `POST` | Validate tag/path and switch active backend/model |
| `/api/models/pull` | `POST` | Stream live Ollama model download progress over SSE and auto-activate |
| `/api/chat` / `/api/chat/stream` | `POST` | Run agent turn (blocking JSON or token/step/confirm SSE stream) |
| `/api/confirm` | `POST` | Resolve pending human-in-the-loop safety confirmation |
| `/api/config` | `POST` | Update backend, model, thinking mode (`/think`), or online search toggle |
| `/api/rag/ingest` | `POST` | Ingest OKF/Markdown/text into `iyal_rag.json` |
| `/api/memory` | `POST` | Save or delete persistent user facts |
| `/api/esp32/sim` | `POST` | Adjust simulated Room1 temperature/humidity/fan/LED states |
| `/api/bench` | `POST` | Run the 50-prompt benchmark suite |

---

## GPU Fine-Tuning (Google Colab T4)

1. Open [`finetune/IYAL_Colab_Train_T4.ipynb`](finetune/IYAL_Colab_Train_T4.ipynb) in Google Colab (**Runtime → Change runtime type → T4 GPU**).
2. The notebook clones this repo, builds `iyal-rs` to generate stratified `sft_*.jsonl` and `dpo_*.jsonl` splits (`gen-data`), runs QLoRA SFT + DPO alignment via [`finetune/train_lora_dpo.py`](finetune/train_lora_dpo.py), evaluates before/after JSON & tool accuracy, and exports `iyal-tuned-Q4_K_M.gguf`.
3. Place the exported `.gguf` inside `models/`—it will appear automatically under **Local GGUF** in the Web UI.

---

## Project Structure

```text
├── benchmarks/
│   └── prompts_50.json          # 50-prompt tool, math, RAG, memory, and safety suite
├── docs/
│   ├── IYAL_Report.tex          # Overleaf-ready academic report (with pgfplots & bibliography)
│   ├── Bibliography.bib         # BibTeX references
│   └── images/                  # Architecture, apparatus, and task map diagrams
├── esp32/
│   ├── esp32_http_node/         # Arduino HTTP/JSON sensor & relay node firmware
│   ├── esp32_mqtt_node/         # Arduino MQTT node firmware
│   ├── esp32_nodes.example.json # Example LAN node config
│   └── README.md
├── finetune/
│   ├── IYAL_Colab_Train_T4.ipynb # Google Colab T4 QLoRA + DPO + GGUF export notebook
│   └── train_lora_dpo.py        # QLoRA SFT + DPO training & merge pipeline
├── knowledge/
│   ├── index.md                 # OKF root index
│   ├── esp32_room1.md           # Canonical Room1 GPIO & safety spec
│   └── iyal_runtime.md          # Canonical runtime & tier spec
├── models/
│   ├── iyal_router_model.bin    # Binary TF-IDF Softmax router weights
│   └── iyal_router_model.json   # JSON TF-IDF Softmax router weights
├── rust/
│   ├── Cargo.toml               # Pure-std Rust package (0 external crates)
│   └── src/
│       ├── main.rs              # CLI entry point & 4 unit/integration test suites
│       ├── agent.rs             # ReAct loop, tool dispatch, OKF+Jev injection, benchmark
│       ├── esp32.rs             # LAN-enforced ESP32 HTTP/sim bridge & confirm gate
│       ├── hardware.rs          # Native Win32 /proc hardware detector & model catalog
│       ├── http.rs              # Pure-Rust HTTP/1.1 + SSE server & Ollama client
│       ├── json.rs              # Zero-dep RFC-8259 JSON parser & serializer
│       ├── math.rs              # Safe recursive-descent AST math evaluator
│       ├── memory.rs            # Persistent key-value facts & rolling turn summaries
│       ├── prompts.rs           # Compact single-context & routed system prompts
│       ├── rag.rs               # OKF YAML parser, hybrid RAG, and Jev System-1 reranker
│       ├── router.rs            # Rule + TF-IDF HybridRouter
│       ├── schema.rs            # JSON Schema & GBNF grammar + repair parser
│       └── trainer.rs           # Pure-Rust dataset generator & router trainer
├── scripts/
│   ├── start_iyal.bat           # Windows 1-click Web UI launcher
│   ├── run_all.ps1              # End-to-end Rust build, gen-data, train-router, and bench
│   ├── setup_android_termux.sh  # Android Termux setup helper
│   └── setup_raspberry_pi.sh    # Raspberry Pi setup helper
└── web/
    └── index.html               # Glassmorphic SSE Web UI + system-aware model picker
```

---

## Project Task Map

![IYAL Project Task Map](docs/images/iyal_task_map.jpg)
