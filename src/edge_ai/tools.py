"""Curated 6-tool runtime interface with safe AST calculator (no eval) and local tools."""

from __future__ import annotations

import ast
import math
import operator
from datetime import datetime, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

import httpx

from edge_ai.esp32_bridge import ESP32Bridge
from edge_ai.memory import MemoryStore
from edge_ai.rag import LocalRAGStore

_BINARY_OPS: dict[type[ast.AST], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.AST], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_FUNCS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
}
_SAFE_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}


def safe_eval_math(expression: str) -> float | int:
    """Safely evaluate arithmetic expressions via Python AST without `eval()`."""
    expr = expression.strip().replace("^", "**")
    if not expr or len(expr) > 200:
        raise ValueError("Expression must be non-empty and <= 200 characters.")
    tree = ast.parse(expr, mode="eval")

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in _SAFE_CONSTS:
                return _SAFE_CONSTS[node.id]
            raise ValueError(f"Unknown identifier '{node.id}'")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Pow):
                base = _eval(node.left)
                exp = _eval(node.right)
                if abs(exp) > 1000 or abs(base) > 1e9:
                    raise ValueError("Exponent or base exceeds safe numeric limits.")
                return float(base**exp)
            if type(node.op) in _BINARY_OPS:
                return _BINARY_OPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = _SAFE_FUNCS.get(node.func.id)
            if fn is None or node.keywords:
                raise ValueError(f"Function '{getattr(node.func, 'id', '?')}' is not allowed.")
            args = [_eval(arg) for arg in node.args]
            return fn(*args)
        raise ValueError(f"Unsupported syntax in expression: {ast.dump(node)}")

    val = float(_eval(tree))
    return int(val) if val.is_integer() else round(val, 8)


class ToolRegistry:
    """Executes the 6 curated coarse tools cleanly and returns JSON-serializable dicts."""

    def __init__(
        self,
        *,
        rag: LocalRAGStore,
        memory: MemoryStore,
        esp32: ESP32Bridge,
        allow_online: bool = False,
    ) -> None:
        self.rag = rag
        self.memory = memory
        self.esp32 = esp32
        self.allow_online = allow_online

    def execute(self, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        """Dispatch tool execution with uniform error handling."""
        try:
            if tool_name == "calculator":
                expr = str(args.get("expression", ""))
                return {"expression": expr, "result": safe_eval_math(expr)}

            if tool_name == "datetime_now":
                tz_name = str(args.get("timezone", "local") or "local")
                if tz_name.lower() == "local":
                    now = datetime.now().astimezone()
                    label = str(now.tzinfo or "local")
                elif tz_name.upper() == "UTC":
                    now = datetime.now(timezone.utc)
                    label = "UTC"
                else:
                    now = datetime.now(ZoneInfo(tz_name))
                    label = tz_name
                return {
                    "timezone": label,
                    "iso": now.isoformat(timespec="seconds"),
                    "readable": now.strftime("%Y-%m-%d %H:%M:%S %Z"),
                }

            if tool_name == "search_notes":
                query = str(args.get("query", ""))
                top_k = max(1, min(8, int(args.get("top_k", 3))))
                hits = self.rag.search(query, top_k=top_k)
                return {
                    "query": query,
                    "results": [
                        {"source": h.source, "snippet": h.snippet, "score": h.score}
                        for h in hits
                    ],
                }

            if tool_name == "web_search":
                if not self.allow_online:
                    return {"status": "offline", "error": "Online web search is disabled."}
                return self._duckduckgo_instant(str(args.get("query", "")))

            if tool_name == "esp32_control":
                action = str(args.get("action", "read")).lower()
                node = str(args.get("node", "room1"))
                target = str(args.get("target", "temp"))
                value = args.get("value")
                if action == "read":
                    return self.esp32.read_sensor(node=node, sensor=target)
                return self.esp32.write_actuator(node=node, device=target, value=value)

            if tool_name == "memory_store":
                action = str(args.get("action", "get")).lower()
                key = str(args.get("key", ""))
                if action == "save":
                    val = str(args.get("value", ""))
                    if not key or not val:
                        return {"error": "Both 'key' and 'value' are required to save memory."}
                    self.memory.save_fact(key, val)
                    return {"status": "ok", "saved": {key: val}}
                if action == "list":
                    return {"status": "ok", "facts": self.memory.list_facts()}
                val = self.memory.get_fact(key)
                return {"status": "ok", "key": key, "value": val}

            return {"error": f"Unknown tool '{tool_name}'."}
        except Exception as exc:
            return {"error": str(exc)}

    @staticmethod
    def _duckduckgo_instant(query: str) -> dict[str, Any]:
        if not query.strip():
            return {"error": "Empty web_search query."}
        with httpx.Client(timeout=8.0) as client:
            resp = client.get(
                "https://api.duckduckgo.com/",
                params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            )
            resp.raise_for_status()
            data = resp.json()
        abstract = data.get("AbstractText") or ""
        related = [t.get("Text", "") for t in data.get("RelatedTopics", [])[:3] if isinstance(t, dict) and t.get("Text")]
        return {"query": query, "abstract": abstract, "related": related}
