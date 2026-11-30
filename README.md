# IYAL — Zero-Lag On-Device LLM + ReAct Agent

**IYAL** is a lightweight, offline-first, dual-runtime (`llama.cpp` GGUF + `Ollama`) agentic AI stack engineered for **phones, low-end/mid-range laptops (4–16 GB RAM), Raspberry Pi, and hybrid ESP32 sensor/actuator nodes**.

## Key Features
- **Auto-Tier Hardware Selection** (`src/edge_ai/hardware.py`): Probes RAM, physical vs logical CPU cores, Apple Silicon, and battery state to choose the fastest Q4_K_M model without RAM swapping.
- **Zero-Lag Hybrid Router** (`src/edge_ai/router.py`): Stage 1 deterministic rule router (`0 ms`) + optional Stage 2 `0.8B` classifier on 16 GB+ machines, plus automatic `/think` vs `/no_think` switching.
- **Constrained JSON + GBNF Decoding** (`src/edge_ai/schema.py`): Enforces `{"tool": ..., "args": ...}` or `{"final": ...}` via `llama.cpp` GBNF grammar or Ollama JSON Schema `format` at `temperature=0`.
- **Curated 6-Tool ReAct Loop** (`src/edge_ai/tools.py`, max 5 steps):
  1. `calculator` — Safe AST math parser (no `eval()`)
  2. `datetime_now` — Local or IANA timezone clock
  3. `search_notes` — Hybrid SQLite FTS5 + vector RAG over `.txt`/`.md`/`.pdf`
  4. `web_search` — Offline-disabled by default; DuckDuckGo Instant API when `--online` is enabled
  5. `esp32_control` — Read sensors & switch allowed actuators over HTTP, MQTT, or built-in simulator
  6. `memory_store` — Persistent SQLite user facts + `<80-word` rolling summarization
- **Hardware-Enforced Safety** (`src/edge_ai/safety.py`): Tool allow-list, private LAN enforcement, servo bounds, and explicit confirmation prompts before switching `relay`, `heater`, `motor`, `lock`, or `pump`.
- **ESP32 Hybrid Firmware** (`esp32/`): Ready-to-flash Arduino HTTP (`esp32_http_node.ino`) and offline MQTT (`esp32_mqtt_node.ino`) receivers with token auth and GPIO pin allow-lists.
- **50-Prompt Benchmark & LoRA/DPO Kit** (`benchmarks/`, `finetune/`): Measures TTFT, tokens/sec, peak RSS RAM, strict JSON validity, and tool accuracy.

## Model Matrix by Device Tier

| Device Tier | RAM / Hardware | Primary Model (`Q4_K_M`) | Context / KV | Notes |
|---|---|---|---|---|
| **Tiny** | `<3 GB` RAM / budget phone | `Qwen3.5-0.8B` (~650 MB) | `n_ctx=2048`, `q8_0` | Rule router only (0 swap) |
| **Mobile / Pi** | `3–6 GB` RAM / Pi 4-5 / low battery | `MiniCPM5-1B` (~950 MB) | `n_ctx=4096`, `q8_0` | Native tool calling + MCP style |
| **Laptop (8 GB)** | `6–12 GB` RAM (e.g. Intel i3/8GB) | `LFM2.5-2.6B` (~1.85 GB) | `n_ctx=4096`, `q8_0` | Hybrid conv+GQA; fast CPU TTFT |
| **Workstation** | `16 GB+` RAM | `Qwen3.5-4B` / `9B` | `n_ctx=4096`, `q8_0` | Optional `0.8B` router & draft spec-dec |

## Quickstart (Using `uv`)

```bash
# 1. Install core dependencies and create .venv
uv sync --extra dev

# 2. Check your machine's detected tier, physical cores, and recommended model
uv run iyal hardware
uv run iyal setup

# 3. Launch the IYAL Web UI (works on laptop & LAN phone browser)
uv run iyal --backend mock ui --host 127.0.0.1 --port 8765
# Or double-click scripts\start_iyal.bat on Windows

# 4. Run one-shot from CLI
uv run iyal --backend mock run "If room1 temp is above 30C then turn on the fan." --trace

# 5. Ingest local docs/notes and query via SQLite hybrid RAG
uv run iyal ingest README.md
uv run iyal --backend mock run "Search my notes for LFM2.5" --trace

# 6. Run the 50-prompt benchmark & pytest suite
uv run iyal --backend mock bench --out benchmarks/last_report.json
uv run pytest
```

## Running with Real Local Models

### Option A: Ollama (Easiest on Windows / macOS / Linux)
```bash
ollama pull lfm2.5:2.6b        # 8 GB laptop tier
# or: ollama pull minicpm5:1b  # 4 GB / mobile / Pi tier
# or: ollama pull qwen3.5:4b   # 16 GB+ tier

uv run edge-ai --backend ollama --model lfm2.5:2.6b chat
```

### Option B: llama.cpp (`llama-cpp-python` or `llama-server`)
```bash
# In-process GGUF with GBNF grammar + q8_0 KV cache + flash attention:
uv sync --extra llamacpp
uv run edge-ai --backend llamacpp --model-path ./models/LFM2.5-2.6B-Q4_K_M.gguf chat

# Or connect to llama-server (great for Termux on Android / Raspberry Pi):
llama-server -m LFM2.5-2.6B-Q4_K_M.gguf -c 4096 -t 2 -ctk q8_0 -ctv q8_0 -fa on --port 8080
uv run edge-ai --backend llama_server chat
```

## Fine-Tuning Your Own Tools (LoRA + DPO)
```bash
uv run python finetune/generate_dataset.py
uv run python finetune/train_local_router.py
# On GPU host / Colab T4 (`finetune/IYAL_Colab_Train_T4.ipynb`):
uv run python finetune/train_lora_dpo.py --model Qwen/Qwen3.5-0.8B --stage both
```

## Native Rust Engine (`iyal-rs`, Ultra-Low Latency)
For maximum speed and minimal RAM overhead (`<1 MB` binary, sub-millisecond routing & RAG):
```bash
cd rust
cargo test
cargo build --release
cd ..

.\rust\target\release\iyal-rs.exe bench
.\rust\target\release\iyal-rs.exe router-bench
.\rust\target\release\iyal-rs.exe run "If room1 temp is above 30C then turn on the fan." --trace
.\rust\target\release\iyal-rs.exe --backend ollama --model qwen3.5:0.8b ui
```
