"""Backend factory resolving Ollama, llama.cpp, OpenAI-compat, or Mock cleanly."""

from __future__ import annotations

from edge_ai.backends.base import LLMBackend
from edge_ai.backends.llamacpp_backend import LlamaCppBackend, LlamaServerBackend
from edge_ai.backends.mock_backend import MockBackend
from edge_ai.backends.ollama_backend import OllamaBackend
from edge_ai.backends.openai_compat_backend import OpenAICompatBackend
from edge_ai.config import AgentConfig
from edge_ai.hardware import ModelRecommendation, recommend_model


def create_backend(
    config: AgentConfig,
    recommendation: ModelRecommendation | None = None,
) -> LLMBackend:
    """Instantiate the configured backend or auto-detect the best available local runtime."""
    rec = recommendation or recommend_model()
    n_threads = config.n_threads or rec.n_threads
    model_name = config.model or rec.ollama_tag

    if config.backend == "mock":
        return MockBackend(model_name=config.model or f"mock-{rec.primary_model}")

    if config.backend == "ollama":
        return OllamaBackend(
            model_name=model_name,
            base_url=config.ollama_url,
            n_ctx=config.n_ctx,
            n_threads=n_threads,
        )

    if config.backend == "llamacpp":
        if not config.model_path:
            raise ValueError("`model_path` must be set when backend='llamacpp'.")
        return LlamaCppBackend(
            model_path=config.model_path,
            n_ctx=config.n_ctx,
            n_threads=n_threads,
            kv_cache_type=config.kv_cache_type,
            flash_attn=config.flash_attn,
            draft_model_path=config.draft_model_path,
        )

    if config.backend == "llama_server":
        return LlamaServerBackend(base_url=config.llama_server_url, model_name=model_name)

    if config.backend == "openai":
        if not config.cloud_api_url:
            raise ValueError("`cloud_api_url` must be set when backend='openai'.")
        return OpenAICompatBackend(
            base_url=config.cloud_api_url,
            model_name=config.cloud_model or model_name,
            api_key_env=config.cloud_api_key_env,
        )

    # Auto mode: prefer explicit GGUF -> running Ollama -> running llama-server -> Mock
    if config.model_path:
        cpp = LlamaCppBackend(
            model_path=config.model_path,
            n_ctx=config.n_ctx,
            n_threads=n_threads,
            kv_cache_type=config.kv_cache_type,
            flash_attn=config.flash_attn,
            draft_model_path=config.draft_model_path,
        )
        if cpp.is_available():
            return cpp

    ollama = OllamaBackend(
        model_name=model_name,
        base_url=config.ollama_url,
        n_ctx=config.n_ctx,
        n_threads=n_threads,
    )
    if ollama.is_available():
        installed = ollama.list_models()
        if installed and model_name not in installed:
            # Pick a lightweight installed model if exact tag isn't pulled yet
            for candidate in installed:
                if any(k in candidate.lower() for k in ("minicpm", "lfm", "qwen", "gemma", "llama", "phi")):
                    ollama.model_name = candidate
                    break
        return ollama

    llama_srv = LlamaServerBackend(base_url=config.llama_server_url, model_name=model_name)
    if llama_srv.is_available():
        return llama_srv

    return MockBackend(model_name=f"mock-{rec.primary_model}")


__all__ = [
    "LLMBackend",
    "LlamaCppBackend",
    "LlamaServerBackend",
    "MockBackend",
    "OllamaBackend",
    "OpenAICompatBackend",
    "create_backend",
]
