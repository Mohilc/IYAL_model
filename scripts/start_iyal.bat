@echo off
cd /d "%~dp0\.."
echo Starting IYAL Pure-Rust Web UI at http://127.0.0.1:8765 ...
if not exist "rust\target\release\iyal-rs.exe" (
  echo Release binary not found; building with Cargo...
  cargo build --release --manifest-path rust\Cargo.toml
)
"rust\target\release\iyal-rs.exe" ui --host 127.0.0.1 --port 8765 --open
