<#
.SYNOPSIS
Opt-in User PATH installer for the local `iyal.exe` release binary.
Only modifies the current user's PATH when explicitly confirmed.
#>
param(
    [switch]$Yes
)

$ReleaseDir = Join-Path (Split-Path $PSScriptRoot -Parent) "rust\target\release"
$ExePath = Join-Path $ReleaseDir "iyal.exe"
if (-not (Test-Path $ExePath)) {
    Write-Error "Compiled binary not found at $ExePath. Run: cargo build --release --manifest-path rust\Cargo.toml"
    exit 1
}

$CurrentUserPath = [Environment]::GetEnvironmentVariable("Path", "User")
$Parts = ($CurrentUserPath -split ';') | Where-Object { $_ -ne "" }
if ($Parts -contains $ReleaseDir) {
    Write-Host "Already on User PATH: $ReleaseDir" -ForegroundColor Green
    exit 0
}

if (-not $Yes) {
    $Reply = Read-Host "Add '$ReleaseDir' to your User PATH? [y/N]"
    if ($Reply -notin @("y", "Y", "yes", "YES")) {
        Write-Host "Cancelled. Use .\iyal.ps1 directly without changing PATH." -ForegroundColor Yellow
        exit 0
    }
}

$NewPath = if ([string]::IsNullOrWhiteSpace($CurrentUserPath)) { $ReleaseDir } else { "$CurrentUserPath;$ReleaseDir" }
[Environment]::SetEnvironmentVariable("Path", $NewPath, "User")
Write-Host "Added '$ReleaseDir' to User PATH. Open a new terminal to run 'iyal'." -ForegroundColor Green
