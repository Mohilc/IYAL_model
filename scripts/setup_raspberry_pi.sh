#!/usr/bin/env bash
set -euo pipefail

# Raspberry Pi 4/5 brain + offline Mosquitto MQTT + pure-Rust IYAL setup
sudo apt-get update
sudo apt-get install -y git cmake build-essential curl mosquitto mosquitto-clients
sudo systemctl enable --now mosquitto

if ! command -v cargo >/dev/null 2>&1; then
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
  source "$HOME/.cargo/env"
fi

if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
  cmake -B "$HOME/llama.cpp/build" "$HOME/llama.cpp"
  cmake --build "$HOME/llama.cpp/build" -j"$(nproc)" --target llama-server
fi

cargo build --profile release-compact --no-default-features --features profile-mobile,http-ui --manifest-path rust/Cargo.toml

echo "Run pure-Rust IYAL with LAN phone access:"
echo "  ./rust/target/release-compact/iyal-rs --backend llama_server ui --host 0.0.0.0 --port 8765"
