# ScreenPilot installation script for Windows 10/11 (PowerShell)
$ErrorActionPreference = "Stop"

Write-Host "Creating Python virtual environment (.venv)..."
if (Get-Command py -ErrorAction SilentlyContinue) {
    py -3.11 -m venv .venv 2>$null; if ($LASTEXITCODE -ne 0) { py -m venv .venv }
} else {
    python -m venv .venv
}

.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install -r requirements.txt
.\.venv\Scripts\pip.exe install -e . --no-deps

if (-not (Test-Path .env) -and (Test-Path .env.example)) {
    Copy-Item .env.example .env
    Write-Host "Created .env from .env.example. Add your OPENROUTER_API_KEY."
}

Write-Host "Done! Run with: .\.venv\Scripts\python.exe -m screenpilot"
