"""Tests for hardware tiering, GBNF/JSON schema parsing, and hybrid routing."""

from __future__ import annotations

from edge_ai.hardware import DeviceProfile, DeviceTier, recommend_model
from edge_ai.router import HybridRouter
from edge_ai.schema import AGENT_GBNF_GRAMMAR, AGENT_JSON_SCHEMA, parse_agent_turn


def test_recommend_model_tiers() -> None:
    tiny = DeviceProfile("Linux", "aarch64", 2.0, 1.1, 4, 4, False, None, False)
    assert recommend_model(tiny).tier == DeviceTier.TINY
    assert recommend_model(tiny).n_ctx == 2048
    assert recommend_model(tiny).use_neural_router is False

    laptop_8gb = DeviceProfile("Windows", "amd64", 7.67, 3.8, 2, 4, False, None, False)
    rec_8gb = recommend_model(laptop_8gb)
    assert rec_8gb.tier == DeviceTier.LAPTOP_8GB
    assert rec_8gb.primary_model == "LFM2.5-2.6B"
    assert rec_8gb.n_threads == 2  # physical cores, not logical
    assert rec_8gb.kv_cache == "q8_0"

    low_bat = DeviceProfile("Windows", "amd64", 7.67, 3.8, 2, 4, True, 12.0, False)
    assert recommend_model(low_bat).tier == DeviceTier.MOBILE_PI
    assert recommend_model(low_bat).primary_model == "MiniCPM5-1B"

    ws = DeviceProfile("Darwin", "arm64", 16.0, 10.5, 8, 8, False, None, True)
    rec_ws = recommend_model(ws)
    assert rec_ws.tier == DeviceTier.WORKSTATION_16GB
    assert rec_ws.preferred_runtime == "mlx"
    assert rec_ws.use_neural_router is True


def test_parse_agent_turn_handles_think_and_fences() -> None:
    raw = '<think>Need calculator for 7*8.</think>\n```json\n{"tool": "calculator", "args": {"expression": "7*8"}}\n```'
    parsed = parse_agent_turn(raw)
    assert parsed.kind == "tool"
    assert parsed.tool == "calculator"
    assert parsed.args == {"expression": "7*8"}
    assert parsed.thought == "Need calculator for 7*8."
    assert parsed.repaired is True

    clean = '{"final": "The answer is 56."}'
    parsed_clean = parse_agent_turn(clean)
    assert parsed_clean.kind == "final"
    assert parsed_clean.final == "The answer is 56."
    assert parsed_clean.repaired is False
    assert "tool-call" in AGENT_GBNF_GRAMMAR
    assert "anyOf" in AGENT_JSON_SCHEMA


def test_hybrid_router_auto_thinking_toggle() -> None:
    router = HybridRouter(thinking_mode="auto")
    d1 = router.classify("Hello! Explain quantization.")
    assert d1.route == "DIRECT"
    assert d1.use_thinking is False

    d2 = router.classify("Calculate 145 * 28")
    assert d2.route == "TOOL"
    assert d2.use_thinking is False

    d3 = router.classify("If room1 temperature is above 30C then turn on the fan.")
    assert d3.route == "COMPLEX"
    assert d3.use_thinking is True
