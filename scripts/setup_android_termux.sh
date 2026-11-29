#!/usr/bin/env bash
set -euo pipefail

# Android Termux setup for IYAL (MiniCPM5-1B / Qwen3.5-0.8B + llama.cpp)
pkg update -y
pkg install -y python git cmake clang ninja

# Build llama-server natively on ARM64 Android
if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
  cmake -B "$HOME/llama.cpp/build" "$HOME/llama.cpp" -DGGML_NATIVE=ON
  cmake --build "$HOME/llama.cpp/build" -j"$(nproc)" --target llama-server
fi

python -m venv .venv
source .venv/bin/activate
pip install -e .

echo "Start llama-server (example MiniCPM5-1B Q4_K_M):"
echo "  $HOME/llama.cpp/build/bin/llama-server -m ./models/MiniCPM5-1B-Q4_K_M.gguf -c 4096 -t 4 -ctk q8_0 -ctv q8_0 -fa on --port 8080 &"
echo "Start IYAL Web UI on phone:"
echo "  iyal --backend llama_server ui --host 127.0.0.1 --port 8765"
