"""Hybrid 2-stage zero-lag router (0 ms rules + optional 0.6B/0.8B classifier)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Literal

from edge_ai.backends.base import LLMBackend
from edge_ai.prompts import ROUTER_SYSTEM_PROMPT
from edge_ai.schema import ROUTER_JSON_SCHEMA

RouteLabel = Literal["DIRECT", "TOOL", "COMPLEX"]

_MATH_PATTERN = re.compile(r"(?:\d+\s*[\+\-\*\/\%]\s*\d+|sqrt\s*\(|calculate|compute)", re.I)
_TIME_PATTERN = re.compile(r"\b(what time|current time|today'?s date|date today|day of week|timezone|utc|ist)\b", re.I)
_RAG_PATTERN = re.compile(r"\b(my notes?|search notes?|in my docs?|pdf|manual|saved notes?)\b", re.I)
_MEMORY_PATTERN = re.compile(r"\b(remember that|my name is|what is my name|recall|save preference|list memory)\b", re.I)
_WEB_PATTERN = re.compile(r"\b(search online|web search|search the web|look up online|latest news)\b", re.I)
_ESP32_PATTERN = re.compile(
    r"\b(esp32|room\d+|sensor|temperature|temp\b|humidity|motion|battery|fan|led|relay|heater|lock|motor|servo|pump)\b",
    re.I,
)
_COMPLEX_PATTERN = re.compile(
    r"\b(if\b.*\b(then|turn|set|switch)|compare|step by step|and also|after checking|both .* and|"
    r"(?:calculate|compute|check|search)\b.*\band\s+(?:save|remember|turn|set))\b",
    re.I,
)
_DIRECT_PATTERN = re.compile(
    r"^(hi|hello|hey|explain|what is (?!the time|\d)|define|translate|summarize|rewrite|write a|how does)\b",
    re.I,
)


@dataclass(frozen=True)
class RouteDecision:
    """Routing outcome controlling tool usage and thinking-mode toggle."""

    route: RouteLabel
    use_thinking: bool
    confidence: float
    reason: str


class HybridRouter:
    """Routes queries with 0 ms heuristics and falls back to a tiny LLM only when needed."""

    def __init__(
        self,
        *,
        router_backend: LLMBackend | None = None,
        use_neural_router: bool = False,
        thinking_mode: str = "auto",
    ) -> None:
        self.router_backend = router_backend
        self.use_neural_router = use_neural_router
        self.thinking_mode = thinking_mode

    def _resolve_thinking(self, route: RouteLabel) -> bool:
        if self.thinking_mode == "on":
            return True
        if self.thinking_mode == "off":
            return False
        return route == "COMPLEX"

    def classify(self, user_message: str) -> RouteDecision:
        """Classify user message into DIRECT, TOOL, or COMPLEX."""
        text = user_message.strip()

        # Pure explanation / translation / summarization queries stay DIRECT even if they mention tech terms
        if _DIRECT_PATTERN.search(text) and not _COMPLEX_PATTERN.search(text):
            return RouteDecision(
                route="DIRECT",
                use_thinking=self._resolve_thinking("DIRECT"),
                confidence=0.92,
                reason="Matched direct chat/explanation/translation pattern.",
            )

        # Conditional / multi-step rule check next
        has_tool_signal = any(
            pat.search(text)
            for pat in (_MATH_PATTERN, _TIME_PATTERN, _RAG_PATTERN, _MEMORY_PATTERN, _WEB_PATTERN, _ESP32_PATTERN)
        )
        if _COMPLEX_PATTERN.search(text) and (has_tool_signal or len(text.split()) > 8):
            return RouteDecision(
                route="COMPLEX",
                use_thinking=self._resolve_thinking("COMPLEX"),
                confidence=0.92,
                reason="Detected conditional or multi-step workflow.",
            )

        if has_tool_signal:
            return RouteDecision(
                route="TOOL",
                use_thinking=self._resolve_thinking("TOOL"),
                confidence=0.95,
                reason="Matched deterministic tool intent.",
            )

        if len(text.split()) <= 5:
            return RouteDecision(
                route="DIRECT",
                use_thinking=self._resolve_thinking("DIRECT"),
                confidence=0.85,
                reason="Short conversational message.",
            )

        if self.use_neural_router and self.router_backend is not None and self.router_backend.is_available():
            try:
                res = self.router_backend.generate(
                    [
                        {"role": "system", "content": ROUTER_SYSTEM_PROMPT},
                        {"role": "user", "content": text},
                    ],
                    json_schema=ROUTER_JSON_SCHEMA,
                    temperature=0.0,
                    max_tokens=24,
                )
                parsed = json.loads(res.text)
                label = parsed.get("route", "TOOL")
                if label in ("DIRECT", "TOOL", "COMPLEX"):
                    return RouteDecision(
                        route=label,
                        use_thinking=self._resolve_thinking(label),
                        confidence=0.85,
                        reason=f"Classified by {self.router_backend.model_name}.",
                    )
            except Exception:
                pass

        # Safe default for ambiguous longer queries: allow tool access without thinking overhead
        return RouteDecision(
            route="TOOL",
            use_thinking=self._resolve_thinking("TOOL"),
            confidence=0.6,
            reason="Ambiguous prompt; allowing single-context tool selection.",
        )
