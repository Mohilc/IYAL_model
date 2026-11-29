"""Constrained JSON schema, GBNF grammar generation, and robust output parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

# Strict JSON Schema enforced via Ollama `format`, OpenAI `response_format`, or LlamaGrammar.
AGENT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "anyOf": [
        {
            "type": "object",
            "properties": {
                "tool": {"type": "string"},
                "args": {"type": "object"},
            },
            "required": ["tool", "args"],
            "additionalProperties": False,
        },
        {
            "type": "object",
            "properties": {
                "final": {"type": "string"},
            },
            "required": ["final"],
            "additionalProperties": False,
        },
    ],
}

# Hand-tuned GBNF grammar for llama.cpp that forces EITHER {"tool": "...", "args": {...}}
# OR {"final": "..."} with zero surrounding prose.
AGENT_GBNF_GRAMMAR = r"""
root   ::= ws (tool-call | final-answer) ws
tool-call ::= "{" ws "\"tool\"" ws ":" ws string ws "," ws "\"args\"" ws ":" ws object ws "}"
final-answer ::= "{" ws "\"final\"" ws ":" ws string ws "}"

value  ::= object | array | string | number | ("true" | "false" | "null") ws
object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
array  ::= "[" ws ( value ("," ws value)* )? "]" ws
string ::= "\"" ( [^"\\\x7F\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
ws     ::= [ \t\n\r]*
""".strip()

ROUTER_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "route": {"type": "string", "enum": ["DIRECT", "TOOL", "COMPLEX"]},
    },
    "required": ["route"],
    "additionalProperties": False,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class ParsedTurn:
    """Structured representation of a single model step."""

    kind: str  # "tool" | "final"
    tool: str | None = None
    args: dict[str, Any] | None = None
    final: str | None = None
    thought: str | None = None
    raw: str = ""
    repaired: bool = False


def extract_thought_and_payload(raw_text: str) -> tuple[str | None, str]:
    """Separate optional <think>...</think> trace from the JSON payload."""
    thoughts: list[str] = []
    for match in _THINK_BLOCK_RE.finditer(raw_text):
        inner = match.group(0)[7:-8].strip()
        if inner:
            thoughts.append(inner)
    cleaned = _THINK_BLOCK_RE.sub("", raw_text).strip()
    return ("\n".join(thoughts) if thoughts else None), cleaned


def _extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Locate and parse the first balanced JSON object from potentially noisy text."""
    fenced = _CODE_FENCE_RE.search(text)
    if fenced:
        try:
            obj = json.loads(fenced.group(1))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[idx:])
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def parse_agent_turn(raw_text: str) -> ParsedTurn:
    """Parse constrained JSON output from an SLM, repairing minor wrapper noise."""
    thought, cleaned = extract_thought_and_payload(raw_text)

    data: dict[str, Any] | None = None
    repaired = False
    try:
        loaded = json.loads(cleaned)
        if isinstance(loaded, dict):
            data = loaded
    except json.JSONDecodeError:
        data = _extract_first_json_object(cleaned)
        repaired = data is not None

    if data is None:
        # Safe fallback: if a tiny model ignores JSON in DIRECT mode, treat plain text as final.
        return ParsedTurn(
            kind="final",
            final=cleaned or "I could not format a valid response.",
            thought=thought,
            raw=raw_text,
            repaired=True,
        )

    if "tool" in data and isinstance(data["tool"], str) and data["tool"].strip():
        args = data.get("args")
        if not isinstance(args, dict):
            args = {}
            repaired = True
        return ParsedTurn(
            kind="tool",
            tool=data["tool"].strip(),
            args=args,
            thought=thought or (str(data["thought"]) if "thought" in data else None),
            raw=raw_text,
            repaired=repaired,
        )

    if "final" in data:
        final_val = data["final"]
        final_str = final_val if isinstance(final_val, str) else json.dumps(final_val)
        return ParsedTurn(
            kind="final",
            final=final_str,
            thought=thought or (str(data["thought"]) if "thought" in data else None),
            raw=raw_text,
            repaired=repaired,
        )

    return ParsedTurn(
        kind="final",
        final=json.dumps(data),
        thought=thought,
        raw=raw_text,
        repaired=True,
    )
