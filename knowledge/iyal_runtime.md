---
type: system
title: IYAL Runtime & Model Tiers
tags: [iyal, ollama, qwen, ram, router, tiny, gguf]
trust: canonical
---
# IYAL Edge Runtime Architecture

- **Pure-Rust Orchestrator (`iyal-rs`):** Zero external crate dependencies; hosts the HTTP/SSE Web UI on port `8765` and Hybrid TF-IDF Router (`DIRECT`, `TOOL`, `COMPLEX`).
- **Tiny RAM Tier (<3 GB total or <1.3 GB free):** Selects `qwen3.5:0.8b` (`Q4_K_M`, `n_ctx=2048`, `n_threads=2`, `kv_cache=q8_0`, `flash_attn=true`).
- **Model Management Endpoints:** `GET /api/models` filters models by detected host RAM (`optimal`, `tight`, `heavy`), and `POST /api/models/pull` streams Ollama downloads over SSE.
