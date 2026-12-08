#!/usr/bin/env bash
set -euo pipefail

# Android Termux setup for pure-Rust IYAL + llama.cpp (MiniCPM5-1B / Qwen3.5-0.8B)
pkg update -y
pkg install -y rust git cmake clang ninja

if [ ! -d "$HOME/llama.cpp" ]; then
  git clone --depth 1 https://github.com/ggml-org/llama.cpp "$HOME/llama.cpp"
  cmake -B "$HOME/llama.cpp/build" "$HOME/llama.cpp" -DGGML_NATIVE=ON
  cmake --build "$HOME/llama.cpp/build" -j"$(nproc)" --target llama-server
fi

cargo build --profile release-compact --no-default-features --features profile-mobile,http-ui --manifest-path rust/Cargo.toml

echo "Start llama-server (example Qwen3.5-0.8B / MiniCPM5-1B Q4_K_M):"
echo "  $HOME/llama.cpp/build/bin/llama-server -m ./models/MiniCPM5-1B-Q4_K_M.gguf -c 4096 -t 4 -ctk q8_0 -ctv q8_0 -fa on --port 8080 &"
echo "Start pure-Rust IYAL Web UI on phone:"
echo "  ./rust/target/release-compact/iyal-rs --backend llama_server ui --host 127.0.0.1 --port 8765"
