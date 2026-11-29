"""Ollama HTTP streaming backend with native JSON Schema constrained decoding."""

from __future__ import annotations

import json
import time
from typing import Any

import httpx

from edge_ai.backends.base import CompletionStats, GenerationResult, TokenCallback


class OllamaBackend:
    """Connects to local Ollama daemon (`http://127.0.0.1:11434`) with zero-lag caching."""

    name = "ollama"

    def __init__(
        self,
        model_name: str,
        *,
        base_url: str = "http://127.0.0.1:11434",
        n_ctx: int = 4096,
        n_threads: int = 2,
        keep_alive: str = "15m",
        timeout_s: float = 120.0,
    ) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.keep_alive = keep_alive
        self.timeout_s = timeout_s

    def list_models(self) -> list[str]:
        """Return installed Ollama model tags, or an empty list if unreachable."""
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                resp.raise_for_status()
                data = resp.json()
                return [m["name"] for m in data.get("models", []) if "name" in m]
        except Exception:
            return []

    def is_available(self) -> bool:
        """Return True when Ollama is running and responsive."""
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.base_url}/api/tags")
                return resp.status_code == 200
        except Exception:
            return False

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
        del gbnf_grammar  # Ollama uses JSON Schema via `format`.
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": True,
            "keep_alive": self.keep_alive,
            "options": {
                "temperature": temperature,
                "num_ctx": self.n_ctx,
                "num_thread": self.n_threads,
                "num_predict": max_tokens,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []
        eval_count = 0
        eval_duration_ns = 0

        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream("POST", f"{self.base_url}/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    token = event.get("message", {}).get("content", "")
                    if token:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(token)
                        if on_token is not None:
                            on_token(token)
                    if event.get("done"):
                        eval_count = int(event.get("eval_count") or len(chunks))
                        eval_duration_ns = int(event.get("eval_duration") or 0)
                        break

        total_ms = (time.perf_counter() - t0) * 1000.0
        tokens = max(1, eval_count or len(chunks))
        if eval_duration_ns > 0:
            tps = tokens / (eval_duration_ns / 1e9)
        else:
            tps = tokens / max(0.001, total_ms / 1000.0)

        return GenerationResult(
            text="".join(chunks),
            stats=CompletionStats(
                backend=self.name,
                model=self.model_name,
                latency_ms=round(total_ms, 2),
                ttft_ms=round(ttft_ms or total_ms, 2),
                tokens_generated=tokens,
                tokens_per_sec=round(tps, 2),
            ),
        )
