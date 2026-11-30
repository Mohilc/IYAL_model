# IYAL — Pure-Rust Zero-Lag On-Device LLM + ReAct Agent

**IYAL** is a pure zero-dependency **Rust** (`iyal-rs`) on-device AI agent and runtime designed for **phones, low-end/mid-range laptops (4–16 GB RAM), Raspberry Pi, and hybrid ESP32 sensor/actuator nodes**, paired with a GPU Colab QLoRA + DPO fine-tuning kit.

## Key Features
- **Pure Compiled Rust Runtime** ([rust/](file:///w:/small%20llm/rust/Cargo.toml)): `0` external crates, `<1 MB` standalone binary (`iyal-rs.exe`), sub-millisecond routing, cosine vector RAG, safe math evaluation, and HTTP/SSE Web UI.
- **Auto-Tier Hardware Selection** ([hardware.rs](file:///w:/small%20llm/rust/src/hardware.rs)): Probes OS RAM & physical CPU cores natively via Win32 FFI / `/proc` to choose `Qwen3.5-0.8B`, `MiniCPM5-1B`, `LFM2.5-2.6B`, or `Qwen3.5-4B/9B` (`Q4_K_M`).
- **Trained Hybrid Router + Binary Weights** ([router.rs](file:///w:/small%20llm/rust/src/router.rs), [trainer.rs](file:///w:/small%20llm/rust/src/trainer.rs)): Stage 1 deterministic rules + Stage 2 TF-IDF Softmax classifier (`iyal_router_model.bin`, `454 KB`), trained and grid-searched natively in pure Rust.
- **Constrained GBNF / JSON Decoding** ([schema.rs](file:///w:/small%20llm/rust/src/schema.rs)): Sends strict JSON Schema (`Ollama format`) and GBNF grammar (`llama-server grammar`) at `temperature=0`.
- **Curated 6-Tool ReAct Loop** (`calculator`, `datetime_now`, `search_notes`, `web_search`, `esp32_control`, `memory_store`) with persistent local RAG/memory and safety confirmation gates ([esp32.rs](file:///w:/small%20llm/rust/src/esp32.rs)).
- **ESP32 Firmware & GPU Fine-Tuning**: Ready-to-flash Arduino HTTP/MQTT nodes ([esp32/](file:///w:/small%20llm/esp32/README.md)) and Google Colab T4 QLoRA + DPO notebook ([IYAL_Colab_Train_T4.ipynb](file:///w:/small%20llm/finetune/IYAL_Colab_Train_T4.ipynb)).

## Build & Run (Pure Rust)

```powershell
# 1. Run unit + integration tests & build release binary
cargo test --manifest-path rust\Cargo.toml
cargo build --release --manifest-path rust\Cargo.toml

# 2. Check hardware tier & setup commands
.\rust\target\release\iyal-rs.exe hardware
.\rust\target\release\iyal-rs.exe setup

# 3. Launch Web UI (or double-click scripts\start_iyal.bat)
.\rust\target\release\iyal-rs.exe ui --open

# 4. Run with Ollama or llama-server
ollama pull qwen3.5:0.8b
.\rust\target\release\iyal-rs.exe --backend ollama --model qwen3.5:0.8b ui --open

# 5. Run full dataset gen, router training, and 50-prompt benchmark sweep
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

## GPU Fine-Tuning (Colab T4 / CUDA)
Upload [finetune/IYAL_Colab_Train_T4.ipynb](file:///w:/small%20llm/finetune/IYAL_Colab_Train_T4.ipynb) to Google Colab (free 16 GB T4 GPU) or run [finetune/train_lora_dpo.py](file:///w:/small%20llm/finetune/train_lora_dpo.py) on a CUDA machine after generating splits via `iyal-rs gen-data`.
