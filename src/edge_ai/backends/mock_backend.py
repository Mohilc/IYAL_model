"""Deterministic local mock backend for offline testing and benchmark verification."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from edge_ai.backends.base import CompletionStats, GenerationResult, TokenCallback

_TEMP_NODE_RE = re.compile(r"\b(room\d+|esp\d+|kitchen|garage|bedroom|living)\b", re.I)
_PIN_VALUE_RE = re.compile(r"\b(fan|led|light|relay|pump|heater|lock|servo)\b", re.I)
_MATH_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?(?:\s*[\+\-\*\/\%\^]\s*[0-9]+(?:\.[0-9]+)?|\s*\*\*?\s*[0-9]+|\s*\(\s*|\s*\))+)")


class MockBackend:
    """Fast deterministic backend simulating a well-prompted 1B-2.6B JSON-constrained agent."""

    name = "mock"

    def __init__(self, model_name: str = "mock-slm-2.6b-q4") -> None:
        self.model_name = model_name

    def is_available(self) -> bool:
        return True

    def _emit(
        self, payload: dict[str, Any], t0: float, on_token: TokenCallback | None
    ) -> GenerationResult:
        text = json.dumps(payload, ensure_ascii=False)
        if on_token is not None:
            for ch in text:
                on_token(ch)
        total_ms = max(0.5, (time.perf_counter() - t0) * 1000.0)
        tokens = max(1, len(text) // 4)
        return GenerationResult(
            text=text,
            stats=CompletionStats(
                backend=self.name,
                model=self.model_name,
                latency_ms=round(total_ms, 2),
                ttft_ms=round(min(total_ms, 0.5), 2),
                tokens_generated=tokens,
                tokens_per_sec=round(tokens / (total_ms / 1000.0), 2),
            ),
        )

    @staticmethod
    def _last_user_and_results(messages: list[dict[str, str]]) -> tuple[str, list[dict[str, Any]]]:
        original_user = ""
        tool_results: list[dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                if content.startswith("TOOL_RESULT:"):
                    raw_res = content[len("TOOL_RESULT:") :].strip()
                    try:
                        parsed = json.loads(raw_res)
                    except json.JSONDecodeError:
                        parsed = {"raw": raw_res}
                    tool_results.append(parsed if isinstance(parsed, dict) else {"value": parsed})
                elif not content.startswith("ROUTER_HINT"):
                    original_user = content
        return original_user, tool_results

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
        del gbnf_grammar, temperature, max_tokens
        t0 = time.perf_counter()

        # Router classification support
        if json_schema and "route" in json_schema.get("properties", {}):
            text = messages[-1].get("content", "").lower()
            if any(k in text for k in ("if ", "then ", "compare", "check", "and turn")):
                return self._emit({"route": "COMPLEX"}, t0, on_token)
            if any(k in text for k in ("calc", "time", "date", "note", "temp", "fan", "led", "remember", "search")):
                return self._emit({"route": "TOOL"}, t0, on_token)
            return self._emit({"route": "DIRECT"}, t0, on_token)

        # Self-check verification support
        if json_schema and "ok" in json_schema.get("properties", {}):
            return self._emit({"ok": True}, t0, on_token)

        user_msg, tool_results = self._last_user_and_results(messages)
        lower = user_msg.lower()

        # Multi-step completion once a tool already returned
        if tool_results:
            last = tool_results[-1]
            # Multi-step conditional ESP32 rule: read temp -> decide fan/heater
            if "value" in last and last.get("target") == "temp" and ("fan" in lower or "relay" in lower or "heater" in lower):
                temp_val = float(last["value"])
                node = str(last.get("node", "room1"))
                device_m = _PIN_VALUE_RE.search(lower)
                device = device_m.group(1).lower() if device_m else "fan"
                thresh_m = re.search(r"(\d+(?:\.\d+)?)", lower.split(node.lower())[-1])
                threshold = float(thresh_m.group(1)) if thresh_m else 30.0
                if ("above" in lower or ">" in lower) and temp_val > threshold and len(tool_results) == 1:
                    return self._emit(
                        {
                            "tool": "esp32_control",
                            "args": {"action": "write", "node": node, "target": device, "value": 1},
                        },
                        t0,
                        on_token,
                    )
                if len(tool_results) == 1 and ("below" in lower or "<" in lower) and temp_val < threshold:
                    return self._emit(
                        {
                            "tool": "esp32_control",
                            "args": {"action": "write", "node": node, "target": device, "value": 1},
                        },
                        t0,
                        on_token,
                    )
                return self._emit(
                    {"final": f"{node} temperature is {temp_val}°C (threshold {threshold}°C), so no switch was needed."},
                    t0,
                    on_token,
                )

            if last.get("status") == "confirmation_required":
                return self._emit(
                    {"final": f"Action cancelled or awaiting confirmation: {last.get('reason', 'confirmation required')}."},
                    t0,
                    on_token,
                )

            if last.get("status") == "offline":
                return self._emit(
                    {"final": "Web search is disabled because offline privacy mode is active."},
                    t0,
                    on_token,
                )

            if "error" in last:
                return self._emit({"final": f"Tool reported an error: {last['error']}"}, t0, on_token)

            # Multi-step calc + memory save
            if "result" in last and ("save" in lower or "remember" in lower) and len(tool_results) == 1:
                return self._emit(
                    {
                        "tool": "memory_store",
                        "args": {"action": "save", "key": "last_calculation", "value": str(last["result"])},
                    },
                    t0,
                    on_token,
                )

            if "results" in last:
                hits = last["results"]
                if not hits:
                    return self._emit({"final": "No matching local notes were found."}, t0, on_token)
                summary = "; ".join(f"{h['source']}: {h['snippet'][:280]}" for h in hits[:2])
                return self._emit({"final": f"From your local notes: {summary}"}, t0, on_token)

            if "result" in last:
                return self._emit({"final": f"The result is {last['result']}."}, t0, on_token)

            if "iso" in last:
                return self._emit({"final": f"Current time ({last.get('timezone', 'local')}): {last['readable']}."}, t0, on_token)

            if last.get("status") == "ok":
                if "key" in last and "value" in last and "saved" not in last:
                    val_str = last["value"] if last["value"] is not None else "not set"
                    return self._emit({"final": f"Your saved {last['key']} is {val_str}."}, t0, on_token)
                if len(tool_results) >= 2 and "value" in tool_results[0] and "target" in tool_results[0]:
                    return self._emit(
                        {
                            "final": (
                                f"{last.get('node', 'room1')} {tool_results[0]['target']} is {tool_results[0]['value']}°C, "
                                f"so I set {last.get('target')} to {last.get('value')}."
                            )
                        },
                        t0,
                        on_token,
                    )
                return self._emit(
                    {"final": f"Done: {last.get('message') or json.dumps(last)}"},
                    t0,
                    on_token,
                )

            if "value" in last and "target" in last:
                return self._emit(
                    {"final": f"{last.get('node', 'node')} {last['target']} reading is {last['value']} {last.get('unit', '')}.".strip()},
                    t0,
                    on_token,
                )

            return self._emit({"final": json.dumps(last)}, t0, on_token)

        # Direct Q&A patterns first (avoid triggering tools on "Explain X" or "Translate 'temp'...")
        if "who are you" in lower or "your name" in lower:
            return self._emit({"final": "I am IYAL, your fast, private on-device assistant and agent."}, t0, on_token)
        if any(lower.startswith(p) for p in ("hi", "hello", "hey", "explain ", "define ", "translate ", "summarize ", "rewrite ", "write a ", "how does ")):
            if "translate" in lower:
                return self._emit({"final": f"Translation (offline): {user_msg}"}, t0, on_token)
            if "summarize" in lower:
                words = user_msg.split()
                return self._emit({"final": "Summary: " + " ".join(words[:20])}, t0, on_token)
            return self._emit({"final": f"Direct answer: {user_msg}"}, t0, on_token)

        # Notes / RAG search BEFORE ESP32 keywords so "Search my notes for GPIO fan pin" uses search_notes
        if any(k in lower for k in ("my note", "my notes", "my doc", "my docs", "pdf", "manual", "rag", "search my")):
            return self._emit({"tool": "search_notes", "args": {"query": user_msg, "top_k": 3}}, t0, on_token)

        # Arithmetic check BEFORE memory so "Calculate 99 * 9 and remember it" computes first
        has_binary_math = bool(re.search(r"\d\s*[\+\-\*\/\%\^]\s*\d", user_msg))
        if has_binary_math or "sqrt(" in lower or lower.startswith(("calculate ", "compute ")):
            math_span = re.search(
                r"((?:sqrt|round|abs|sin|cos|tan|log|min|max|[0-9\.\(\)\+\-\*\/\%\^]|\s)+)",
                re.sub(r"^(?:calculate|compute|what is|eval)\s+", "", user_msg, flags=re.I),
                re.I,
            )
            if math_span:
                expr = math_span.group(1).strip()
                if expr and any(op in expr for op in ("+", "-", "*", "/", "%", "^", "sqrt")):
                    return self._emit({"tool": "calculator", "args": {"expression": expr}}, t0, on_token)

        if "remember" in lower or "my name is" in lower or ("save " in lower and "prefer" in lower):
            name_m = re.search(r"my name is\s+([a-zA-Z0-9_-]+)", user_msg, re.I)
            if name_m:
                return self._emit(
                    {"tool": "memory_store", "args": {"action": "save", "key": "user_name", "value": name_m.group(1)}},
                    t0,
                    on_token,
                )
            return self._emit(
                {"tool": "memory_store", "args": {"action": "save", "key": "user_note", "value": user_msg}},
                t0,
                on_token,
            )

        if "what is my name" in lower or "recall" in lower or "list memory" in lower:
            action = "list" if "list" in lower else "get"
            return self._emit(
                {"tool": "memory_store", "args": {"action": action, "key": "user_name"}},
                t0,
                on_token,
            )

        if any(
            k in lower
            for k in (
                "esp32",
                "sensor",
                "temp",
                "humidity",
                "light",
                "motion",
                "battery",
                "fan",
                "led",
                "relay",
                "heater",
                "lock",
                "motor",
                "servo",
                "pump",
            )
        ):
            node_m = _TEMP_NODE_RE.search(lower)
            node = node_m.group(1).lower() if node_m else "room1"
            target_m = re.search(r"\b(temp|temperature|humidity|light|motion|battery|fan|led|relay|heater|lock|motor|pump|servo)\b", lower)
            target = target_m.group(1) if target_m else "temp"
            if target == "temperature":
                target = "temp"
            if any(w in lower for w in ("turn on", "enable", "switch on", "unlock", "activate", "set ")) and "if " not in lower:
                val = 0 if "off" in lower else 1
                return self._emit(
                    {"tool": "esp32_control", "args": {"action": "write", "node": node, "target": target, "value": val}},
                    t0,
                    on_token,
                )
            if any(w in lower for w in ("turn off", "disable", "switch off")):
                return self._emit(
                    {"tool": "esp32_control", "args": {"action": "write", "node": node, "target": target, "value": 0}},
                    t0,
                    on_token,
                )
            return self._emit(
                {"tool": "esp32_control", "args": {"action": "read", "node": node, "target": "temp" if "if " in lower else target}},
                t0,
                on_token,
            )

        if any(k in lower for k in ("time", "date", "today", "clock")):
            tz = "UTC" if "utc" in lower else ("Asia/Kolkata" if "kolkata" in lower or "ist" in lower else "local")
            return self._emit({"tool": "datetime_now", "args": {"timezone": tz}}, t0, on_token)

        if any(k in lower for k in ("web search", "search online", "search the web", "latest news")):
            return self._emit({"tool": "web_search", "args": {"query": user_msg}}, t0, on_token)

        return self._emit({"final": f"Direct answer: {user_msg}"}, t0, on_token)
