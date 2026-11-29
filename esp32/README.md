# ESP32 / ESP32-S3 Hybrid Sensor & Actuator Nodes

An ESP32 (320-520 KB SRAM, up to 8 MB PSRAM on S3) cannot run a useful 1B+ LLM on-chip. Instead, **IYAL** uses a **split Brain + Node** architecture:

```
Phone / Laptop / Raspberry Pi (Brain: 0.8B-2.6B Q4_K_M + ReAct Agent)
        │  Local LAN HTTP or Offline MQTT (Mosquitto)
        ▼
ESP32 / ESP32-S3 Node (Tiny JSON receiver + GPIO pin allow-list + TinyML wake-word)
```

## Choosing Transport
- **HTTP (`esp32_http_node.ino`)**: Simplest for 1-2 nodes. Uses `X-Edge-Token` header and `/cmd` POST endpoint.
- **MQTT (`esp32_mqtt_node.ino`)**: Best for multi-node smart home/lab setups. Runs offline on a local Mosquitto broker (`edge/<node_id>/cmd` & `edge/<node_id>/res`).

## Safety & Hardening Checklist
1. Always enforce the **pin/device allow-list on the ESP32 itself** — never trust the LLM alone for GPIO numbers.
2. Put ESP32 nodes on an **isolated local Wi-Fi/VLAN**; `ESP32Bridge(lan_only=True)` blocks public-IP HTTP calls.
3. High-risk targets (`relay`, `heater`, `motor`, `lock`, `pump`) trigger `SafetyPolicy` human confirmation in Python before dispatch.
4. For **ESP32-S3 voice input**: run TFLite Micro / Edge Impulse wake-word locally on the S3, then stream PCM audio over local TCP/WebSocket to `whisper.cpp` (`tiny` / `base.en`) on the brain device.
5. For battery sensor nodes: use `esp_deep_sleep_start()` between periodic telemetry publishes.
