"""Integration tests for IYAL Web UI, SSE streaming, RAG ingest, and safety confirmation flow."""

from __future__ import annotations

import json
import threading
from pathlib import Path

import httpx

from edge_ai.config import AgentConfig
from edge_ai.server import create_server


def test_web_ui_status_rag_and_streaming_confirm(tmp_path: Path) -> None:
    cfg = AgentConfig(backend="mock", data_dir=tmp_path / "web_db")
    server = create_server(cfg, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    try:
        with httpx.Client(timeout=10.0) as client:
            html_resp = client.get(f"{base}/")
            assert html_resp.status_code == 200
            assert "IYAL" in html_resp.text

            status = client.get(f"{base}/api/status").json()
            assert status["ai_name"] == "IYAL"
            assert status["device"]["physical_cores"] >= 1

            ing = client.post(
                f"{base}/api/rag/ingest",
                json={"source": "notes/lab.md", "content": "Backup sensor pin is GPIO 18 on room1."},
            )
            assert ing.json()["chunks_added"] == 1

            chat = client.post(
                f"{base}/api/chat",
                json={"message": "Search my notes for backup sensor pin."},
            )
            assert chat.status_code == 200
            assert "18" in chat.json()["final_answer"]

            # Test SSE streaming + interactive safety confirmation approval for heater
            events: list[dict] = []
            with client.stream(
                "POST",
                f"{base}/api/chat/stream",
                json={"message": "Turn on the heater in room1."},
            ) as stream:
                for line in stream.iter_lines():
                    if not line or not line.startswith("data: "):
                        continue
                    ev = json.loads(line[6:])
                    events.append(ev)
                    if ev["type"] == "confirm_required":
                        conf = client.post(
                            f"{base}/api/confirm",
                            json={"confirm_id": ev["confirm_id"], "approved": True},
                        )
                        assert conf.json()["resolved"] is True

            done_ev = [e for e in events if e["type"] == "done"]
            assert len(done_ev) == 1
            assert done_ev[0]["tool_calls_made"] == 1
            post_status = client.get(f"{base}/api/status").json()
            assert post_status["esp32_room1"]["devices"]["heater"] == 1
    finally:
        server.shutdown()
        server.server_close()
