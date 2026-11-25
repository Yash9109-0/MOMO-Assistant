# Build a single-folder Windows executable with PyInstaller
$ErrorActionPreference = "Stop"

.\.venv\Scripts\python.exe -m pip install "pyinstaller>=6.0.0"
.\.venv\Scripts\pyinstaller.exe --noconfirm --clean screenpilot.spec
Write-Host "Built: dist\ScreenPilot\ScreenPilot.exe"
