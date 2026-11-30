"""End-to-end tests for EdgeAgent ReAct loop, live local HTTP ESP32 bridge, and 50-prompt benchmark."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from edge_ai.agent import EdgeAgent
from edge_ai.benchmark_runner import run_suite
from edge_ai.config import AgentConfig
from edge_ai.esp32_bridge import ESP32NodeConfig


def test_agent_multistep_esp32_conditional_and_memory(tmp_path: Path) -> None:
    cfg = AgentConfig(backend="mock", data_dir=tmp_path / "db")
    assert cfg.ai_name == "IYAL"
    agent = EdgeAgent(cfg)
    intro = agent.run("Hello! Who are you?", session_id="s_intro")
    assert "IYAL" in intro.final_answer
    agent.esp32.set_sim_sensor("room1", "temp", 33.5)

    res = agent.run("If room1 temp is above 30C then turn on the fan.", session_id="s_esp")
    assert res.route.route == "COMPLEX"
    assert res.tool_calls_made == 2
    assert "33.5" in res.final_answer
    assert agent.esp32.get_sim_state("room1")["devices"]["fan"] == 1

    # Memory save & recall across turns + IANA timezone lookup
    agent.run("Remember that my name is Mohil.", session_id="s_mem")
    assert agent.memory.get_fact("user_name") == "Mohil"
    recall = agent.run("What is my name?", session_id="s_mem")
    assert recall.route.route == "TOOL"
    assert "Mohil" in recall.final_answer

    tz_res = agent.run("What is the current time in Asia/Kolkata?", session_id="s_tz")
    assert tz_res.route.route == "TOOL"
    assert "Asia/Kolkata" in tz_res.final_answer


def test_esp32_http_bridge_real_server(tmp_path: Path) -> None:
    state = {"fan": 0}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.headers.get("X-Edge-Token") != "secret123":
                self.send_response(401)
                self.end_headers()
                self.wfile.write(b'{"error":"unauthorized"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            if body["tool"] == "esp32_read":
                resp = {"result": 29.8, "unit": "C"}
            elif body["tool"] == "esp32_write" and body["args"]["pin_or_device"] == "fan":
                state["fan"] = body["args"]["value"]
                resp = {"status": "ok"}
            else:
                resp = {"error": "forbidden"}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *_args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        agent = EdgeAgent(AgentConfig(backend="mock", data_dir=tmp_path / "http_db"))
        agent.esp32.register_node(
            ESP32NodeConfig(
                node_id="room2",
                transport="http",
                endpoint=f"http://127.0.0.1:{port}",
                shared_token="secret123",
            )
        )
        r_read = agent.esp32.read_sensor(node="room2", sensor="temp")
        assert r_read["value"] == 29.8
        r_write = agent.esp32.write_actuator(node="room2", device="fan", value=1)
        assert r_write["status"] == "ok"
        assert state["fan"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_benchmark_50_prompts_passes(tmp_path: Path) -> None:
    report_path = tmp_path / "report.json"
    exit_code = run_suite(
        prompts_path=Path("benchmarks/prompts_50.json"),
        backend_kind="mock",
        out_path=report_path,
    )
    assert exit_code == 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["total_prompts"] == 50
    assert report["passed"] == 50
    assert report["pass_rate_pct"] == 100.0
