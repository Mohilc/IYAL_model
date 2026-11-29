"""Base interfaces and telemetry models for local and remote LLM backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol

TokenCallback = Callable[[str], None]


@dataclass(frozen=True)
class CompletionStats:
    """Latency and throughput telemetry for a single model generation."""

    backend: str
    model: str
    latency_ms: float
    ttft_ms: float
    tokens_generated: int
    tokens_per_sec: float


@dataclass(frozen=True)
class GenerationResult:
    """Model response text paired with execution telemetry."""

    text: str
    stats: CompletionStats


class LLMBackend(Protocol):
    """Protocol shared by Ollama, llama.cpp, OpenAI-compat, and Mock backends."""

    name: str
    model_name: str

    def is_available(self) -> bool:
        """Return True if the runtime is reachable and ready."""

    def generate(
        self,
        messages: list[dict[str, str]],
        *,
        json_schema: dict[str, Any] | None = None,
        gbnf_grammar: str | None = None,
        temperature: float = 0.0,
        max_tokens: int = 256,
        on_token: TokenCallback | None = None,
    ) -> GenerationResult:
        """Generate a completion, streaming tokens to `on_token` when provided."""
