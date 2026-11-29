#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi 4/5 brain + offline Mosquitto MQTT broker setup for IYAL
sudo apt-get update
sudo apt-get install -y python3-venv python3-pip git cmake build-essential mosquitto mosquitto-clients

sudo systemctl enable --now mosquitto

if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
  cmake -B "$HOME/llama.cpp/build" "$HOME/llama.cpp"
  cmake --build "$HOME/llama.cpp/build" -j"$(nproc)" --target llama-server
fi

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[mqtt]"

echo "Run IYAL with LAN phone access + offline MQTT ESP32 control:"
echo "  iyal --backend llama_server ui --host 0.0.0.0 --port 8765"
