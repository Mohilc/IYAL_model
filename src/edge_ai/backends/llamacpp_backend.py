"""llama.cpp local GGUF and llama-server HTTP backends with GBNF constrained decoding."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import httpx

from edge_ai.backends.base import CompletionStats, GenerationResult, TokenCallback

_KV_TYPE_MAP = {"f16": 1, "q8_0": 8, "q4_0": 2}


class LlamaCppBackend:
    """In-process llama-cpp-python backend with GBNF, q8 KV cache, and prompt caching."""

    name = "llamacpp"

    def __init__(
        self,
        model_path: str,
        *,
        n_ctx: int = 4096,
        n_threads: int = 2,
        kv_cache_type: str = "q8_0",
        flash_attn: bool = True,
        draft_model_path: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.model_name = Path(model_path).name
        self.n_ctx = n_ctx
        self.n_threads = n_threads
        self.kv_cache_type = kv_cache_type
        self.flash_attn = flash_attn
        self.draft_model_path = draft_model_path
        self._llm: Any = None
        self._grammar_cache: dict[str, Any] = {}

    def is_available(self) -> bool:
        """Check whether llama-cpp-python is importable and the GGUF file exists."""
        if not self.model_path or not Path(self.model_path).is_file():
            return False
        try:
            import llama_cpp  # noqa: F401
            return True
        except ImportError:
            return False

    def _ensure_loaded(self) -> Any:
        if self._llm is not None:
            return self._llm
        from llama_cpp import Llama

        kv_code = _KV_TYPE_MAP.get(self.kv_cache_type, 8)
        kwargs: dict[str, Any] = {
            "model_path": self.model_path,
            "n_ctx": self.n_ctx,
            "n_threads": self.n_threads,
            "flash_attn": self.flash_attn,
            "type_k": kv_code,
            "type_v": kv_code,
            "verbose": False,
        }
        if self.draft_model_path and Path(self.draft_model_path).is_file():
            try:
                from llama_cpp.llama_speculative import LlamaPromptLookupDecoding
                kwargs["draft_model"] = LlamaPromptLookupDecoding(num_pred_tokens=6)
            except Exception:
                pass
        self._llm = Llama(**kwargs)
        return self._llm

    def _get_grammar(self, json_schema: dict[str, Any] | None, gbnf_grammar: str | None) -> Any:
        from llama_cpp import LlamaGrammar

        if gbnf_grammar:
            if gbnf_grammar not in self._grammar_cache:
                self._grammar_cache[gbnf_grammar] = LlamaGrammar.from_string(gbnf_grammar, verbose=False)
            return self._grammar_cache[gbnf_grammar]
        if json_schema is not None:
            key = json.dumps(json_schema, sort_keys=True)
            if key not in self._grammar_cache:
                self._grammar_cache[key] = LlamaGrammar.from_json_schema(key, verbose=False)
            return self._grammar_cache[key]
        return None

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
        llm = self._ensure_loaded()
        grammar = self._get_grammar(json_schema, gbnf_grammar)

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []

        stream = llm.create_chat_completion(
            messages=messages,
            grammar=grammar,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.get("choices", [{}])[0].get("delta", {}).get("content", "")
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


class LlamaServerBackend:
    """Connects to llama.cpp's `llama-server` HTTP daemon (works on laptop, Pi, or Termux)."""

    name = "llama_server"

    def __init__(
        self,
        *,
        base_url: str = "http://127.0.0.1:8080",
        model_name: str = "local-gguf",
        timeout_s: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name
        self.timeout_s = timeout_s

    def is_available(self) -> bool:
        try:
            with httpx.Client(timeout=2.0) as client:
                resp = client.get(f"{self.base_url}/health")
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
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "cache_prompt": True,
            "stream": True,
        }
        if gbnf_grammar:
            payload["grammar"] = gbnf_grammar
        elif json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "edge_turn", "schema": json_schema},
            }

        t0 = time.perf_counter()
        ttft_ms: float | None = None
        chunks: list[str] = []

        with httpx.Client(timeout=self.timeout_s) as client:
            with client.stream("POST", f"{self.base_url}/v1/chat/completions", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    raw_data = line[6:].strip()
                    if raw_data == "[DONE]":
                        break
                    event = json.loads(raw_data)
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
