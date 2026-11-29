"""Safety policy, tool allow-lists, argument validation, and confirmation gates."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable

from edge_ai.backends.base import LLMBackend
from edge_ai.prompts import SELF_CHECK_PROMPT

ConfirmationHandler = Callable[[str, dict[str, Any], str], bool]

ALLOWED_TOOLS = frozenset(
    {
        "calculator",
        "datetime_now",
        "search_notes",
        "web_search",
        "esp32_control",
        "memory_store",
    }
)

# Physical actuators / destructive targets that always require explicit human confirmation.
CONFIRM_REQUIRED_TARGETS = frozenset({"relay", "mains", "heater", "motor", "lock", "door", "pump", "oven", "stove"})
ALLOWED_ESP32_TARGETS = frozenset(
    {"temp", "humidity", "light", "motion", "battery", "fan", "led", "relay", "servo", "display", "heater", "motor", "lock", "pump"}
)


@dataclass
class SafetyDecision:
    allowed: bool
    requires_confirmation: bool = False
    reason: str = ""


def default_deny_confirmation(tool_name: str, args: dict[str, Any], reason: str) -> bool:
    """Safe non-interactive fallback: refuse destructive/high-power actions if no UI callback exists."""
    del tool_name, args, reason
    return False


@dataclass
class SafetyPolicy:
    """Enforces tool allow-listing, ESP32 physical bounds, privacy mode, and confirmation prompts."""

    allow_online: bool = False
    enable_self_check: bool = True
    allowed_tools: frozenset[str] = ALLOWED_TOOLS
    allowed_esp32_targets: frozenset[str] = ALLOWED_ESP32_TARGETS
    confirm_targets: frozenset[str] = CONFIRM_REQUIRED_TARGETS
    confirmation_handler: ConfirmationHandler = field(default=default_deny_confirmation)

    def check_tool_call(
        self,
        tool_name: str,
        args: dict[str, Any],
        *,
        user_prompt: str = "",
        backend: LLMBackend | None = None,
    ) -> SafetyDecision:
        if tool_name not in self.allowed_tools:
            return SafetyDecision(allowed=False, reason=f"Tool '{tool_name}' is not in the allow-list.")

        if tool_name == "web_search" and not self.allow_online:
            return SafetyDecision(allowed=False, reason="Offline privacy mode is active; web_search is disabled.")

        if tool_name == "esp32_control":
            action = str(args.get("action", "")).lower()
            target = str(args.get("target", "")).lower()
            if action not in {"read", "write"}:
                return SafetyDecision(allowed=False, reason=f"Invalid ESP32 action '{action}'. Use 'read' or 'write'.")
            if target not in self.allowed_esp32_targets:
                return SafetyDecision(allowed=False, reason=f"ESP32 target '{target}' is not in hardware allow-list.")
            if action == "write":
                val = args.get("value")
                if target == "servo" and isinstance(val, (int, float)) and not (0 <= float(val) <= 180):
                    return SafetyDecision(allowed=False, reason="Servo angle must be between 0 and 180 degrees.")
                if target in self.confirm_targets:
                    reason = f"Confirm ESP32 write on high-risk device '{target}' (node={args.get('node')}, value={val})."
                    approved = self.confirmation_handler(tool_name, args, reason)
                    if not approved:
                        return SafetyDecision(allowed=False, requires_confirmation=True, reason=reason)

        if tool_name == "memory_store":
            action = str(args.get("action", "")).lower()
            if action not in {"save", "get", "list"}:
                return SafetyDecision(allowed=False, reason=f"Unsupported memory_store action '{action}'.")

        # Optional lightweight LLM self-check on non-trivial writes when using real local models
        if (
            self.enable_self_check
            and backend is not None
            and getattr(backend, "name", "") != "mock"
            and tool_name == "esp32_control"
            and str(args.get("action", "")).lower() == "write"
            and backend.is_available()
        ):
            try:
                res = backend.generate(
                    [
                        {"role": "system", "content": SELF_CHECK_PROMPT},
                        {"role": "user", "content": f"USER: {user_prompt}\nPROPOSED: {tool_name}({json.dumps(args)})"},
                    ],
                    json_schema={
                        "type": "object",
                        "properties": {"ok": {"type": "boolean"}, "reason": {"type": "string"}},
                        "required": ["ok"],
                    },
                    temperature=0.0,
                    max_tokens=48,
                )
                verdict = json.loads(res.text)
                if not verdict.get("ok", True):
                    return SafetyDecision(
                        allowed=False,
                        reason=f"Self-check flagged unsafe/mismatched arguments: {verdict.get('reason', 'unknown')}",
                    )
            except Exception:
                pass

        return SafetyDecision(allowed=True)
