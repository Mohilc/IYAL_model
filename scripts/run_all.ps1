$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

Write-Host "`n[1/9] Running Rust unit & integration tests (all profiles)..."
cargo test --manifest-path rust\Cargo.toml
cargo test --manifest-path rust\Cargo.toml --no-default-features --features profile-iot
cargo test --manifest-path rust\Cargo.toml --no-default-features --features profile-mobile

Write-Host "`n[2/9] Building release binary (iyal-rs.exe)..."
cargo build --release --manifest-path rust\Cargo.toml
$iyal = ".\rust\target\release\iyal-rs.exe"

Write-Host "`n[3/9] Hardware tier, adaptive deploy plan & model auto-selection..."
& $iyal hardware
& $iyal deploy --target iot --arch aarch64

Write-Host "`n[4/9] Device setup commands..."
& $iyal setup

Write-Host "`n[5/9] Single-context prompt check..."
& $iyal prompt | Select-Object -First 8

Write-Host "`n[6/9] Generating stratified datasets & training pure-Rust TF-IDF router..."
& $iyal gen-data
& $iyal train-router
& $iyal router-bench

Write-Host "`n[7/9] Local RAG ingest + search & persistent memory..."
& $iyal --data-dir .edge_ai_verify ingest README.md
& $iyal --data-dir .edge_ai_verify --backend mock run "Search my notes for Qwen3.5" --trace
& $iyal --data-dir .edge_ai_verify --backend mock run "Remember that my name is Mohil." --trace
& $iyal --data-dir .edge_ai_verify --backend mock run "What is my name?" --trace

Write-Host "`n[8/9] Multi-step ESP32 conditional agent loop..."
& $iyal --data-dir .edge_ai_verify --backend mock run "If room1 temp is above 30C then turn on the fan." --trace

Write-Host "`n[9/9] Running 50-prompt Rust benchmark..."
& $iyal --backend mock bench
Remove-Item -Recurse -Force .edge_ai_verify, finetune\data -ErrorAction SilentlyContinue

Write-Host "`nALL PURE-RUST CHECKS PASSED."
