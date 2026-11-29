"""OpenAI-compatible backend for LM Studio, vLLM, MLX server, or consented cloud fallback."""

from __future__ import annotations

import json
import os
import time
from typing import Any

import httpx

from edge_ai.backends.base import CompletionStats, GenerationResult, TokenCallback


class OpenAICompatBackend:
    """OpenAI `/v1/chat/completions` streaming client."""

    name = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        api_key_env: str = "EDGE_AI_CLOUD_KEY",
        timeout_s: float = 60.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.api_key_env = api_key_env
        self.timeout_s = timeout_s

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        token = os.environ.get(self.api_key_env)
        if token:
            headers["Authorization"] = f"Bearer {token}"
        return headers

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.5) as client:
                resp = client.get(f"{self.base_url}/v1/models", headers=self._headers())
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
        del gbnf_grammar
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
        }
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "edge_turn", "strict": True, "schema": json_schema},
            }

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream(
                "POST",
                f"{self.base_url}/v1/chat/completions",
                headers=self._headers(),
                json=payload,
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw = line[6:].strip()
                    if raw == "[DONE]":
                        break
                    event = json.loads(raw)
                    delta = event.get("choices", [{}])[0].get("delta", {}).get("content", "")
                    if delta:
                        if ttft_ms is None:
                            ttft_ms = (time.perf_counter() - t0) * 1000.0
                        chunks.append(delta)
                        if on_token is not None:
                            on_token(delta)

        total_ms = (time.perf_counter() - t0) * 1000.0
        tokens = max(1, len(chunks))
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
