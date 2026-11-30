"""ReAct agent orchestrator with constrained JSON decoding, safety gates, and telemetry."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from edge_ai.backends import LLMBackend, OpenAICompatBackend, create_backend
from edge_ai.backends.base import CompletionStats, TokenCallback
from edge_ai.config import AgentConfig
from edge_ai.esp32_bridge import ESP32Bridge
from edge_ai.hardware import DeviceProfile, ModelRecommendation, detect_device, recommend_model
from edge_ai.memory import MemoryStore
from edge_ai.prompts import build_system_prompt
from edge_ai.rag import LocalRAGStore
from edge_ai.router import HybridRouter, RouteDecision
from edge_ai.safety import ConfirmationHandler, SafetyPolicy, default_deny_confirmation
from edge_ai.schema import AGENT_GBNF_GRAMMAR, AGENT_JSON_SCHEMA, ParsedTurn, parse_agent_turn
from edge_ai.tools import ToolRegistry

CloudConsentHandler = Callable[[str], bool]


@dataclass(frozen=True)
class AgentStep:
    """Telemetry and payload trace for a single ReAct step."""

    step: int
    parsed: ParsedTurn
    tool_result: dict[str, Any] | None
    stats: CompletionStats


@dataclass
class AgentResult:
    """Complete result from running EdgeAgent on one user prompt."""

    final_answer: str
    route: RouteDecision
    steps: list[AgentStep] = field(default_factory=list)
    total_latency_ms: float = 0.0
    avg_ttft_ms: float = 0.0
    avg_tokens_per_sec: float = 0.0
    used_cloud_fallback: bool = False

    @property
    def tool_calls_made(self) -> int:
        return sum(1 for s in self.steps if s.parsed.kind == "tool")


class EdgeAgent:
    """Zero-lag on-device agent uniting hybrid routing, ReAct loop, local RAG, memory, and ESP32."""

    def __init__(
        self,
        config: AgentConfig | None = None,
        *,
        backend: LLMBackend | None = None,
        confirmation_handler: ConfirmationHandler | None = None,
        cloud_consent_handler: CloudConsentHandler | None = None,
    ) -> None:
        self.config = config or AgentConfig()
        self.device: DeviceProfile = detect_device()
        self.recommendation: ModelRecommendation = recommend_model(self.device)
        self.backend: LLMBackend = backend or create_backend(self.config, self.recommendation)

        self.config.data_dir.mkdir(parents=True, exist_ok=True)
        self.rag = LocalRAGStore(self.config.db_path)
        self.memory = MemoryStore(self.config.db_path)
        self.esp32 = ESP32Bridge(lan_only=not self.config.allow_online)
        if self.config.esp32_nodes_file:
            self.esp32.load_nodes_file(self.config.esp32_nodes_file)

        self.safety = SafetyPolicy(
            allow_online=self.config.allow_online,
            enable_self_check=self.config.enable_self_check,
            confirmation_handler=confirmation_handler or default_deny_confirmation,
        )
        self.tools = ToolRegistry(
            rag=self.rag,
            memory=self.memory,
            esp32=self.esp32,
            allow_online=self.config.allow_online,
        )
        use_neural = (
            self.config.use_neural_router
            if self.config.use_neural_router is not None
            else self.recommendation.use_neural_router
        )
        self.router = HybridRouter(
            router_backend=self.backend if use_neural else None,
            use_neural_router=use_neural,
            thinking_mode=self.config.thinking_mode,
        )
        self.cloud_consent_handler = cloud_consent_handler

    def set_online(self, enabled: bool) -> None:
        self.config.allow_online = enabled
        self.safety.allow_online = enabled
        self.tools.allow_online = enabled

    def run(
        self,
        user_message: str,
        *,
        session_id: str = "default",
        on_token: TokenCallback | None = None,
    ) -> AgentResult:
        """Execute routing + constrained ReAct loop (up to max_steps) and persist memory."""
        t_start = time.perf_counter()
        route = self.router.classify(user_message)
        facts = self.memory.list_facts()
        summary = self.memory.get_summary(session_id)
        sys_prompt = build_system_prompt(
            ai_name=self.config.ai_name,
            prompt_mode=self.config.prompt_mode,
            thinking_enabled=route.use_thinking,
            allow_online=self.config.allow_online,
            memory_facts=facts,
            conversation_summary=summary,
            esp32_nodes=self.esp32.list_nodes(),
        )

        recent_turns = self.memory.get_recent_turns(
            session_id,
            max_tokens=max(400, self.config.context_budget_tokens // 2),
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
        messages.extend(recent_turns)
        messages.append({"role": "user", "content": user_message})

        steps: list[AgentStep] = []
        final_answer: str | None = None
        # Allow up to max_steps even if router guessed DIRECT, in case the LLM still calls a tool.
        max_iters = max(1, self.config.max_steps)

        for step_idx in range(1, max_iters + 1):
            temp = self.config.chat_temperature if route.route == "DIRECT" else self.config.temperature
            gen = self.backend.generate(
                messages,
                json_schema=AGENT_JSON_SCHEMA,
                gbnf_grammar=AGENT_GBNF_GRAMMAR,
                temperature=temp,
                max_tokens=self.config.max_tokens,
                on_token=on_token,
            )
            parsed = parse_agent_turn(gen.text)

            if parsed.kind == "final" or parsed.tool is None:
                steps.append(AgentStep(step=step_idx, parsed=parsed, tool_result=None, stats=gen.stats))
                final_answer = parsed.final or ""
                break

            decision = self.safety.check_tool_call(
                parsed.tool,
                parsed.args or {},
                user_prompt=user_message,
                backend=self.backend,
            )
            if not decision.allowed:
                tool_res: dict[str, Any] = {
                    "status": "confirmation_required" if decision.requires_confirmation else "denied",
                    "reason": decision.reason,
                }
            else:
                tool_res = self.tools.execute(parsed.tool, parsed.args or {})

            steps.append(AgentStep(step=step_idx, parsed=parsed, tool_result=tool_res, stats=gen.stats))
            messages.append({"role": "assistant", "content": json.dumps({"tool": parsed.tool, "args": parsed.args or {}})})
            messages.append({"role": "user", "content": f"TOOL_RESULT: {json.dumps(tool_res, ensure_ascii=False)}"})

        used_cloud = False
        if final_answer is None:
            # Optional cloud fallback ONLY when explicitly enabled AND user consents
            if self.config.allow_cloud_fallback and self.config.cloud_api_url and self.cloud_consent_handler:
                if self.cloud_consent_handler(user_message):
                    cloud = OpenAICompatBackend(
                        base_url=self.config.cloud_api_url,
                        model_name=self.config.cloud_model or "gpt-4o-mini",
                        api_key_env=self.config.cloud_api_key_env,
                    )
                    if cloud.is_available():
                        c_res = cloud.generate(messages, json_schema=AGENT_JSON_SCHEMA, temperature=0.0)
                        c_parsed = parse_agent_turn(c_res.text)
                        final_answer = c_parsed.final or c_res.text
                        used_cloud = True

        if final_answer is None:
            completed = [f"{s.parsed.tool} -> {s.tool_result}" for s in steps if s.parsed.tool]
            final_answer = (
                f"Reached step limit ({self.config.max_steps}). Progress so far: "
                + ("; ".join(completed) if completed else "no tools completed.")
            )

        self.memory.add_turn(session_id, "user", user_message)
        self.memory.add_turn(session_id, "assistant", final_answer)
        self.memory.maybe_summarize(
            session_id,
            backend=self.backend,
            trigger_tokens=self.config.summary_trigger_tokens,
        )

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        avg_ttft = round(sum(s.stats.ttft_ms for s in steps) / max(1, len(steps)), 2)
        avg_tps = round(sum(s.stats.tokens_per_sec for s in steps) / max(1, len(steps)), 2)

        return AgentResult(
            final_answer=final_answer,
            route=route,
            steps=steps,
            total_latency_ms=total_ms,
            avg_ttft_ms=avg_ttft,
            avg_tokens_per_sec=avg_tps,
            used_cloud_fallback=used_cloud,
        )
