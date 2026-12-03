<#
.SYNOPSIS
Local PowerShell launcher for IYAL without requiring global PATH changes.
.EXAMPLE
.\iyal.ps1 --help
.\iyal.ps1 hardware
.\iyal.ps1 model import models/iyal-tuned-Q4_K_M.gguf
#>
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$IyalArgs
)

$Root = $PSScriptRoot
$ExePaths = @(
    (Join-Path $Root "rust\target\release\iyal.exe"),
    (Join-Path $Root "rust\target\release\iyal-rs.exe"),
    (Join-Path $Root "rust\target\debug\iyal.exe")
)

$Exe = $ExePaths | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $Exe) {
    Write-Host "[IYAL] Release binary not found; building pure-Rust executable..." -ForegroundColor Cyan
    & cargo build --release --manifest-path (Join-Path $Root "rust\Cargo.toml")
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
    $Exe = Join-Path $Root "rust\target\release\iyal.exe"
}

& $Exe @IyalArgs
exit $LASTEXITCODE
