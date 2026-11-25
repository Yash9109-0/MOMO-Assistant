#!/usr/bin/env bash
# Build a single-folder Linux bundle with PyInstaller
set -euo pipefail

python -m pip install "pyinstaller>=6.0.0"
pyinstaller --noconfirm --clean screenpilot.spec
echo "Built: dist/ScreenPilot/ScreenPilot"
