@echo off
cd /d "%~dp0\.."
echo Starting IYAL On-Device AI Web UI at http://127.0.0.1:8765 ...
start "" "http://127.0.0.1:8765"
uv run iyal ui --host 127.0.0.1 --port 8765
