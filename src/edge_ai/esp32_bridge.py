"""ESP32 / ESP32-S3 hybrid tool bridge supporting HTTP, MQTT, and virtual simulation."""

from __future__ import annotations

import ipaddress
import json
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class ESP32NodeConfig:
    """Configuration and local hardware allow-list for a single ESP32 node."""

    node_id: str
    transport: str = "sim"  # "http" | "mqtt" | "sim"
    endpoint: str = "http://192.168.1.50"
    shared_token: str = "change-me-local-secret"
    mqtt_broker: str = "127.0.0.1"
    mqtt_port: int = 1883
    mqtt_prefix: str = "edge"
    allowed_sensors: tuple[str, ...] = ("temp", "humidity", "light", "motion", "battery")
    allowed_devices: tuple[str, ...] = ("fan", "led", "relay", "servo", "display", "heater", "motor", "lock", "pump")


def is_local_network_url(url: str) -> bool:
    """Ensure ESP32 HTTP endpoints stay on localhost or private LAN ranges."""
    parsed = urllib.parse.urlparse(url)
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return False
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
        return ip.is_private or ip.is_loopback
    except ValueError:
        return False


class ESP32Bridge:
    """Dispatches validated sensor reads and actuator writes to ESP32 nodes."""

    def __init__(self, *, lan_only: bool = True, timeout_s: float = 4.0) -> None:
        self.lan_only = lan_only
        self.timeout_s = timeout_s
        self.nodes: dict[str, ESP32NodeConfig] = {
            "room1": ESP32NodeConfig(node_id="room1", transport="sim"),
        }
        self._sim_state: dict[str, dict[str, Any]] = {
            "room1": {
                "sensors": {"temp": 32.4, "humidity": 54.0, "light": 410, "motion": 0, "battery": 96},
                "devices": {"fan": 0, "led": 0, "relay": 0, "servo": 0, "heater": 0, "lock": 1},
            }
        }

    def register_node(self, config: ESP32NodeConfig) -> None:
        self.nodes[config.node_id] = config
        if config.transport == "sim" and config.node_id not in self._sim_state:
            self._sim_state[config.node_id] = {
                "sensors": {"temp": 24.5, "humidity": 48.0, "light": 300, "motion": 0, "battery": 100},
                "devices": {"fan": 0, "led": 0, "relay": 0, "servo": 0},
            }

    def load_nodes_file(self, path: Path) -> None:
        if not path.is_file():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("nodes", []):
            cfg = ESP32NodeConfig(
                node_id=item["node_id"],
                transport=item.get("transport", "http"),
                endpoint=item.get("endpoint", "http://192.168.1.50"),
                shared_token=item.get("shared_token", "change-me-local-secret"),
                mqtt_broker=item.get("mqtt_broker", "127.0.0.1"),
                mqtt_port=int(item.get("mqtt_port", 1883)),
                mqtt_prefix=item.get("mqtt_prefix", "edge"),
            )
            self.register_node(cfg)

    def set_sim_sensor(self, node: str, sensor: str, value: Any) -> None:
        self._sim_state.setdefault(node, {"sensors": {}, "devices": {}})["sensors"][sensor] = value

    def get_sim_state(self, node: str) -> dict[str, Any]:
        return self._sim_state.get(node, {})

    def list_nodes(self) -> list[str]:
        return sorted(self.nodes.keys())

    def read_sensor(self, *, node: str, sensor: str) -> dict[str, Any]:
        cfg = self.nodes.get(node)
        if cfg is None:
            return {"error": f"Unknown ESP32 node '{node}'. Known nodes: {', '.join(self.list_nodes())}"}
        sensor_l = sensor.lower()
        if sensor_l not in cfg.allowed_sensors:
            return {"error": f"Sensor '{sensor_l}' is not allowed on node '{node}'."}

        if cfg.transport == "sim":
            val = self._sim_state.get(node, {}).get("sensors", {}).get(sensor_l, 25.0)
            unit = {"temp": "C", "humidity": "%", "light": "lux", "battery": "%"}.get(sensor_l, "")
            return {"node": node, "target": sensor_l, "value": val, "unit": unit, "transport": "sim"}

        payload = {"tool": "esp32_read", "args": {"node": node, "sensor": sensor_l}}
        if cfg.transport == "http":
            return self._send_http(cfg, payload)
        if cfg.transport == "mqtt":
            return self._send_mqtt(cfg, payload, expect_reply=True)
        return {"error": f"Unsupported transport '{cfg.transport}'."}

    def write_actuator(self, *, node: str, device: str, value: Any) -> dict[str, Any]:
        cfg = self.nodes.get(node)
        if cfg is None:
            return {"error": f"Unknown ESP32 node '{node}'. Known nodes: {', '.join(self.list_nodes())}"}
        dev_l = device.lower()
        if dev_l not in cfg.allowed_devices:
            return {"error": f"Device '{dev_l}' is not allowed on node '{node}'."}

        if cfg.transport == "sim":
            self._sim_state.setdefault(node, {"sensors": {}, "devices": {}})["devices"][dev_l] = value
            return {"status": "ok", "node": node, "target": dev_l, "value": value, "transport": "sim"}

        payload = {"tool": "esp32_write", "args": {"node": node, "pin_or_device": dev_l, "value": value}}
        if cfg.transport == "http":
            return self._send_http(cfg, payload)
        if cfg.transport == "mqtt":
            return self._send_mqtt(cfg, payload, expect_reply=True)
        return {"error": f"Unsupported transport '{cfg.transport}'."}

    def _send_http(self, cfg: ESP32NodeConfig, payload: dict[str, Any]) -> dict[str, Any]:
        if self.lan_only and not is_local_network_url(cfg.endpoint):
            return {"error": f"Blocked non-LAN endpoint '{cfg.endpoint}' by privacy policy."}
        url = f"{cfg.endpoint.rstrip('/')}/cmd"
        headers = {"X-Edge-Token": cfg.shared_token, "Content-Type": "application/json"}
        with httpx.Client(timeout=self.timeout_s) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "result" in data and "value" not in data and payload["tool"] == "esp32_read":
                return {
                    "node": cfg.node_id,
                    "target": payload["args"]["sensor"],
                    "value": data["result"],
                    "transport": "http",
                }
            return data if isinstance(data, dict) else {"result": data}

    def _send_mqtt(self, cfg: ESP32NodeConfig, payload: dict[str, Any], *, expect_reply: bool = True) -> dict[str, Any]:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            return {"error": "MQTT transport requires `paho-mqtt` (`uv add paho-mqtt` or `pip install edge-ai[mqtt]`)."}

        cmd_topic = f"{cfg.mqtt_prefix}/{cfg.node_id}/cmd"
        res_topic = f"{cfg.mqtt_prefix}/{cfg.node_id}/res"
        response_box: dict[str, Any] = {}
        envelope = {**payload, "token": cfg.shared_token, "ts": int(time.time())}

        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

        def on_message(_client: Any, _userdata: Any, msg: Any) -> None:
            try:
                response_box["data"] = json.loads(msg.payload.decode("utf-8"))
            except Exception:
                response_box["data"] = {"raw": msg.payload.decode("utf-8", errors="ignore")}

        client.on_message = on_message
        client.connect(cfg.mqtt_broker, cfg.mqtt_port, keepalive=15)
        if expect_reply:
            client.subscribe(res_topic, qos=1)
        client.loop_start()
        try:
            client.publish(cmd_topic, json.dumps(envelope), qos=1)
            deadline = time.monotonic() + self.timeout_s
            while expect_reply and "data" not in response_box and time.monotonic() < deadline:
                time.sleep(0.05)
        finally:
            client.loop_stop()
            client.disconnect()

        if "data" not in response_box:
            return {"error": f"ESP32 MQTT timeout waiting on {res_topic}"}
        return response_box["data"]
