"""Zero-dependency HTTP + Server-Sent Events (SSE) web app server for IYAL."""

from __future__ import annotations

import json
import queue
import threading
import uuid
import webbrowser
from functools import partial
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from edge_ai.agent import EdgeAgent
from edge_ai.config import AgentConfig

_WEB_DIR = Path(__file__).parent / "web"


class ConfirmationBroker:
    """Thread-safe pending-confirmation registry bridging Agent safety gates and UI clicks."""

    def __init__(self, timeout_s: float = 45.0) -> None:
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, dict[str, bool]]] = {}

    def request(
        self,
        event_queue: queue.Queue[dict[str, Any]],
        tool_name: str,
        args: dict[str, Any],
        reason: str,
    ) -> bool:
        confirm_id = uuid.uuid4().hex[:10]
        evt = threading.Event()
        box = {"approved": False}
        with self._lock:
            self._pending[confirm_id] = (evt, box)
        event_queue.put(
            {
                "type": "confirm_required",
                "confirm_id": confirm_id,
                "tool": tool_name,
                "args": args,
                "reason": reason,
            }
        )
        evt.wait(timeout=self.timeout_s)
        with self._lock:
            self._pending.pop(confirm_id, None)
        return box["approved"]

    def resolve(self, confirm_id: str, approved: bool) -> bool:
        with self._lock:
            entry = self._pending.get(confirm_id)
            if entry is None:
                return False
            evt, box = entry
            box["approved"] = approved
            evt.set()
            return True


class _AppState:
    def __init__(self, agent: EdgeAgent) -> None:
        self.agent = agent
        self.lock = threading.Lock()
        self.broker = ConfirmationBroker()


class IYALRequestHandler(BaseHTTPRequestHandler):
    """Serves the single-page IYAL UI and JSON/SSE API routes."""

    def __init__(self, *args: Any, state: _AppState, **kwargs: Any) -> None:
        self.state = state
        super().__init__(*args, **kwargs)

    def log_message(self, *_args: Any) -> None:
        return

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
        data = json.loads(raw) if raw.strip() else {}
        return data if isinstance(data, dict) else {}

    def _send_json(self, payload: Any, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path in {"/", "/index.html"}:
            html = (_WEB_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if self.path == "/api/status":
            with self.state.lock:
                ag = self.state.agent
                payload = {
                    "ai_name": ag.config.ai_name,
                    "allow_online": ag.config.allow_online,
                    "backend": {"name": ag.backend.name, "model": ag.backend.model_name},
                    "device": {
                        "os_name": ag.device.os_name,
                        "total_ram_gb": ag.device.total_ram_gb,
                        "available_ram_gb": ag.device.available_ram_gb,
                        "physical_cores": ag.device.physical_cores,
                        "logical_cores": ag.device.logical_cores,
                    },
                    "recommendation": {
                        "tier": ag.recommendation.tier.value,
                        "primary_model": ag.recommendation.primary_model,
                        "quant": ag.recommendation.quant,
                        "n_ctx": ag.recommendation.n_ctx,
                    },
                    "rag_chunks": ag.rag.count_chunks(),
                    "memory_facts": ag.memory.list_facts(),
                    "esp32_room1": ag.esp32.get_sim_state("room1"),
                }
            self._send_json(payload)
            return

        self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        try:
            if self.path == "/api/chat":
                body = self._read_json()
                msg = str(body.get("message", ""))
                with self.state.lock:
                    if "thinking_mode" in body:
                        self.state.agent.router.thinking_mode = str(body["thinking_mode"])
                    if "allow_online" in body:
                        self.state.agent.set_online(bool(body["allow_online"]))
                    res = self.state.agent.run(msg, session_id=str(body.get("session_id", "web")))
                self._send_json(
                    {
                        "final_answer": res.final_answer,
                        "route": res.route.route,
                        "tool_calls_made": res.tool_calls_made,
                        "latency_ms": res.total_latency_ms,
                        "tokens_per_sec": res.avg_tokens_per_sec,
                    }
                )
                return

            if self.path == "/api/chat/stream":
                self._handle_chat_stream()
                return

            if self.path == "/api/confirm":
                body = self._read_json()
                ok = self.state.broker.resolve(str(body.get("confirm_id", "")), bool(body.get("approved", False)))
                self._send_json({"resolved": ok})
                return

            if self.path == "/api/esp32/sim":
                body = self._read_json()
                node = str(body.get("node", "room1"))
                sensor = str(body.get("sensor", "temp"))
                val = body.get("value", 25.0)
                with self.state.lock:
                    self.state.agent.esp32.set_sim_sensor(node, sensor, val)
                self._send_json({"status": "ok", "node": node, "sensor": sensor, "value": val})
                return

            if self.path == "/api/rag/ingest":
                body = self._read_json()
                source = str(body.get("source", "notes/web_note.md"))
                content = str(body.get("content", ""))
                with self.state.lock:
                    chunks = self.state.agent.rag.ingest_text(source, content)
                self._send_json({"status": "ok", "chunks_added": chunks})
                return

            if self.path == "/api/bench":
                from edge_ai.benchmark_runner import run_suite

                out_file = self.state.agent.config.data_dir / "web_bench_report.json"
                run_suite(
                    prompts_path=Path("benchmarks/prompts_50.json"),
                    backend_kind=self.state.agent.backend.name,
                    model=self.state.agent.backend.model_name,
                    model_path=self.state.agent.config.model_path,
                    out_path=out_file,
                )
                self._send_json(json.loads(out_file.read_text(encoding="utf-8")))
                return

            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_chat_stream(self) -> None:
        body = self._read_json()
        msg = str(body.get("message", ""))
        session_id = str(body.get("session_id", "web"))
        ev_queue: queue.Queue[dict[str, Any] | None] = queue.Queue()

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def worker() -> None:
            try:
                with self.state.lock:
                    ag = self.state.agent
                    if "thinking_mode" in body:
                        ag.router.thinking_mode = str(body["thinking_mode"])
                    if "allow_online" in body:
                        ag.set_online(bool(body["allow_online"]))
                    prev_confirm = ag.safety.confirmation_handler
                    ag.safety.confirmation_handler = lambda t, a, r: self.state.broker.request(ev_queue, t, a, r)
                    try:
                        res = ag.run(
                            msg,
                            session_id=session_id,
                            on_token=lambda tok: ev_queue.put({"type": "token", "token": tok}),
                        )
                    finally:
                        ag.safety.confirmation_handler = prev_confirm
                ev_queue.put(
                    {
                        "type": "done",
                        "final_answer": res.final_answer,
                        "route": res.route.route,
                        "tool_calls_made": res.tool_calls_made,
                        "latency_ms": res.total_latency_ms,
                        "tokens_per_sec": res.avg_tokens_per_sec,
                    }
                )
            except Exception as exc:
                ev_queue.put({"type": "error", "error": str(exc)})
            finally:
                ev_queue.put(None)

        threading.Thread(target=worker, daemon=True).start()
        while True:
            item = ev_queue.get()
            if item is None:
                break
            chunk = f"data: {json.dumps(item, ensure_ascii=False)}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()


def create_server(
    config: AgentConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    agent: EdgeAgent | None = None,
) -> ThreadingHTTPServer:
    """Create a multi-threaded HTTP+SSE server hosting the IYAL app."""
    ag = agent or EdgeAgent(config or AgentConfig())
    state = _AppState(ag)
    handler_cls = partial(IYALRequestHandler, state=state)
    return ThreadingHTTPServer((host, port), handler_cls)


def serve_ui(
    config: AgentConfig | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    open_browser: bool = False,
) -> None:
    """Run the IYAL web app until interrupted."""
    server = create_server(config, host=host, port=port)
    actual_port = server.server_address[1]
    url_host = "127.0.0.1" if host == "0.0.0.0" else host
    url = f"http://{url_host}:{actual_port}"
    print(f"IYAL Web UI listening at {url} (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
