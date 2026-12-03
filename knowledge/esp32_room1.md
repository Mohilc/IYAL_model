---
type: hardware
title: ESP32 Room1 Wiring & Relays
tags: [esp32, room1, gpio, fan, heater, led, dht22, wiring]
trust: canonical
---
# ESP32 Room1 Node Specification

- **Node ID:** `room1`
- **Temperature & Humidity Sensor:** DHT22 connected to **GPIO 4**.
- **Cooling Fan Relay:** Active-high relay connected to **GPIO 26** (requires confirmation for manual control or automated rule triggers).
- **Heater Relay & Status LED:** Protected behind IYAL's mandatory human-in-the-loop safety confirmation gate (`esp32_control`).
- **Local Transport:** HTTP/JSON or MQTT over local LAN (`is_local_lan_host` enforced).
