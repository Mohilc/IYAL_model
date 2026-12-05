# IYAL Hybrid SLM Architecture

IYAL implements a modular three-layer hybrid AI architecture built around a zero-external-crate pure-Rust runtime (`rust/src/`):

```mermaid
flowchart TD
    U[User Query / CLI / Web UI / ESP32] --> R["Rust Core Router (IYALR2 14 KB · 2.35 us/query)"]
    R -->|"Deterministic Tools / Chains"| FSM["Neuro-Symbolic FSM (< 2 ms · 0 LLM Tokens)"]
    R -->|"Needs Context / Reasoning"| JEV["Local OKF + Jev Reranker (local_confidence)"]
    JEV -->|"confidence >= threshold (0.56)"| LOCAL["Local SLM Core (Native .iyal / Ollama / llama-server)"]
    JEV -->|"confidence < threshold (unmet)"| EXT["Confidence-Gated ExternalRetriever Plugins"]
    EXT -->|"LocalHttpFeed / OnlineWebApi + Optional Cache"| LOCAL
    LOCAL -->|"Final Reply + Telemetry"| LOG["AlignmentPipeline (alignment_feedback.jsonl)"]
    LOG -->|"iyal align curate / POST /api/align/curate"| SPLIT["Leakage-Free SFT / DPO / Router Splits"]
    SPLIT -->|"On-Device Immediate Re-alignment"| R
    SPLIT -->|"GPU QLoRA + DPO (train_lora_dpo.py)"| GGUF["Quantized .gguf -> .iyal v1 Weights"]
    GGUF --> LOCAL
```

---

## 1. Rust-Managed Local Core (`agent.rs`, `router.rs`, `inference/`, `compiler/`, `tensor/`)
- **Privacy & Speed First:** Every query starts in `AgentEngine::run_with_events` (`rust/src/agent.rs`).
- **Hybrid Routing:** `HybridRouter` (`rust/src/router.rs`) combines deterministic safety/tool guards with an `IYALR2` sparse softmax classifier (`14.03 KB`, `u64` FNV1a hashed n-grams + `i8` weights, zero heap strings at inference time).
- **Zero-Token Fast Path:** Unambiguous calculator, calendar (`datetime_now`), memory, OKF lookup, and ESP32 chains execute directly in Rust in `< 2 ms`.
- **Local Neural Execution:** Remaining turns stay on-device via `BackendKind::Native` (`.iyal` v1 / GGUF with `AVX2+FMA` SIMD kernels) or local HTTP (`Ollama` / `llama-server`), using compact prompts (`prompts.rs`) and capped KV contexts.

---

## 2. Confidence-Gated Retrieval Pipeline (`retrieval.rs`, `rag.rs`)
- **Zero Model Bloat:** Real-time and post-cutoff facts are never baked into static model weights for every fact; instead, `ConfidenceGatedRetriever` runs local OKF + Jev (`rag.search_jev`) first.
- **Strict Gating (`local_confidence_threshold = 0.56`):**
  - When `jev.confidence >= 0.56`, IYAL injects `[OKF+Jev Verified Context]` and **skips all external fetches**.
  - **Only when confidence is unmet (`< 0.56`)**, registered `ExternalRetriever` plugins execute in order (`LocalHttpFeedRetriever` for LAN/service APIs, `OnlineWebApiRetriever` when `allow_online == true` for DuckDuckGo/Wikipedia JSON APIs).
  - Returned snippets can be cached locally as `trust: external` OKF entries so repeat queries stay offline and sub-millisecond.
- **Extensibility:** Add any custom data source by implementing `ExternalRetriever` (`name`, `is_remote`, `fetch`) and calling `eng.register_retriever(...)` or `POST /api/retrieval/config`.

---

## 3. Continuous Weight-Alignment & Fine-Tuning Pipeline (`alignment.rs`, `trainer.rs`, `finetune/train_lora_dpo.py`)
- **Telemetry & Preference Capture:** `AlignmentPipeline` automatically records high-signal drift events (`repaired_json`, `external_retrieval_augmented`, or `confidence < 0.70`) and user corrections (`iyal align feedback` / `POST /api/align/feedback`) through an extensible `AlignmentFeedbackSink` trait (`JsonlFeedbackSink` default).
- **Curation with Strict Guardrails:** `AlignmentPipeline::curate_and_realign_router` (`iyal align curate` / `POST /api/align/curate`) merges validated feedback via `trainer::generate_datasets_with_extra`, enforcing `parse_agent_turn` JSON schema checks (`invalid_json == 0`) and held-out deduplication (`train_test_overlap == 0`).
- **Two-Tier Re-Alignment:**
  1. **Instant On-Device Router Alignment:** Retrains and hot-reloads compact `IYALR2` weights locally on CPU in `~2.7 s`.
  2. **Neural Weight QLoRA + DPO Alignment:** Uses [`finetune/train_lora_dpo.py`](../finetune/train_lora_dpo.py) and [`finetune/IYAL_Colab_Train_T4.ipynb`](../finetune/IYAL_Colab_Train_T4.ipynb) on GPU (`--quant Q4_K_M | Q3_K_S | Q2_K`) to emit updated GGUF / `.iyal` weights.
