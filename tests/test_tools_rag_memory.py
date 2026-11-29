"""Tests for safe AST math, local SQLite RAG, persistent memory, and safety policy."""

from __future__ import annotations

from pathlib import Path

import pytest

from edge_ai.memory import MemoryStore
from edge_ai.rag import LocalRAGStore
from edge_ai.safety import SafetyPolicy
from edge_ai.tools import safe_eval_math


def test_safe_eval_math_blocks_code_injection() -> None:
    assert safe_eval_math("145 * 28 + 19") == 4079
    assert safe_eval_math("sqrt(144) + 2^3") == 20
    assert safe_eval_math("round(pi, 2)") == 3.14

    for evil in ("__import__('os').system('echo hi')", "open('x')", "2 ** 50000", "a + b"):
        with pytest.raises(ValueError):
            safe_eval_math(evil)


def test_local_rag_hybrid_fts_and_vector(tmp_path: Path) -> None:
    rag = LocalRAGStore(tmp_path / "test.db")
    n = rag.ingest_text("notes/gpio.md", "Room1 cooling fan relay uses GPIO 26 and DHT22 is on GPIO 4.")
    assert n == 1
    rag.ingest_text("notes/shopping.md", "Buy coffee beans and USB-C cables.")

    hits = rag.search("GPIO fan relay pin", top_k=2)
    assert hits
    assert hits[0].source == "notes/gpio.md"
    assert "GPIO 26" in hits[0].snippet


def test_memory_persistence_and_compaction(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "mem.db")
    mem.save_fact("user_name", "Mohil")
    mem.save_fact("esp32_room1", "192.168.1.50")
    assert mem.get_fact("user_name") == "Mohil"
    assert mem.list_facts()["esp32_room1"] == "192.168.1.50"

    for i in range(10):
        mem.add_turn("s1", "user", f"Turn {i}: checking room1 sensor data and fan thresholds " * 5)
    summary = mem.maybe_summarize("s1", trigger_tokens=50, keep_recent=2)
    assert summary is not None
    assert len(summary.split()) <= 80
    assert len(mem.get_recent_turns("s1", max_tokens=5000)) == 2


def test_safety_policy_gates_high_risk_and_offline() -> None:
    policy = SafetyPolicy(allow_online=False)
    assert policy.check_tool_call("web_search", {"query": "news"}).allowed is False
    assert policy.check_tool_call("unknown_tool", {}).allowed is False
    assert policy.check_tool_call("esp32_control", {"action": "write", "node": "room1", "target": "servo", "value": 300}).allowed is False

    heater_check = policy.check_tool_call("esp32_control", {"action": "write", "node": "room1", "target": "heater", "value": 1})
    assert heater_check.allowed is False
    assert heater_check.requires_confirmation is True

    approved_policy = SafetyPolicy(allow_online=False, confirmation_handler=lambda *_args: True)
    assert approved_policy.check_tool_call("esp32_control", {"action": "write", "node": "room1", "target": "heater", "value": 1}).allowed is True
