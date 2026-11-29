"""Configuration models for Edge-AI runtime."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

BackendKind = Literal["auto", "ollama", "llamacpp", "llama_server", "openai", "mock"]
ThinkingMode = Literal["off", "auto", "on"]
PromptMode = Literal["single_context", "modular"]


@dataclass
class AgentConfig:
    """Runtime configuration for EdgeAgent.

    Defaults are tuned for zero-lag on-device execution on 4-8 GB systems.
    """

    backend: BackendKind = "auto"
    model: str | None = None
    model_path: str | None = None
    draft_model_path: str | None = None
    ollama_url: str = "http://127.0.0.1:11434"
    llama_server_url: str = "http://127.0.0.1:8080"

    # Decoding & runtime speed settings
    n_ctx: int = 4096
    n_threads: int | None = None  # None -> auto-detect physical cores
    kv_cache_type: Literal["f16", "q8_0", "q4_0"] = "q8_0"
    flash_attn: bool = True
    temperature: float = 0.0  # greedy for deterministic tool calling
    chat_temperature: float = 0.4  # used only for pure DIRECT chat when desired
    max_tokens: int = 256
    prompt_cache: bool = True

    # Agent identity, loop & context budget
    ai_name: str = "IYAL"
    max_steps: int = 5
    context_budget_tokens: int = 3000
    summary_trigger_tokens: int = 2600
    prompt_mode: PromptMode = "single_context"
    thinking_mode: ThinkingMode = "auto"
    enable_self_check: bool = True
    use_neural_router: bool | None = None  # None -> auto based on RAM tier

    # Privacy, safety & optional cloud fallback
    allow_online: bool = False
    allow_cloud_fallback: bool = False
    cloud_api_url: str | None = None
    cloud_model: str | None = None
    cloud_api_key_env: str = "EDGE_AI_CLOUD_KEY"
    auto_confirm_safe_only: bool = True

    # Storage paths
    data_dir: Path = field(default_factory=lambda: Path(".edge_ai"))
    esp32_nodes_file: Path | None = None

    @property
    def db_path(self) -> Path:
        return self.data_dir / "edge_ai.db"
