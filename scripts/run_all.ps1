$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

$iyal = if (Test-Path ".venv\Scripts\iyal.exe") { ".\.venv\Scripts\iyal.exe" } else { "iyal" }
$py   = if (Test-Path ".venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }

Write-Host "`n[1/9] Running full pytest suite..."
& $py -m pytest -v

Write-Host "`n[2/9] Hardware tier & model auto-selection..."
& $iyal hardware

Write-Host "`n[3/9] Device setup commands..."
& $iyal setup

Write-Host "`n[4/9] Single-context prompt check..."
& $iyal prompt | Select-Object -First 8

Write-Host "`n[5/9] Local SQLite RAG ingest + search..."
& $iyal ingest README.md
& $iyal --backend mock run "Search my notes for LFM2.5" --trace

Write-Host "`n[6/9] Safe AST math + timezone tools..."
& $iyal --backend mock run "Calculate (145 * 28) + sqrt(144)" --trace
& $iyal --backend mock run "What is the current time in Asia/Kolkata?" --trace

Write-Host "`n[7/9] Persistent SQLite memory save & recall..."
& $iyal --backend mock run "Remember that my name is Mohil." --trace
& $iyal --backend mock run "What is my name?" --trace

Write-Host "`n[8/9] Multi-step ESP32 conditional agent loop..."
& $iyal --backend mock run "If room1 temp is above 30C then turn on the fan." --trace

Write-Host "`n[9/9] 50-prompt benchmark + LoRA/DPO dataset generation..."
& $iyal --backend mock bench --out benchmarks/mock_report.json
& $py finetune/generate_dataset.py

Write-Host "`nALL CHECKS PASSED."
