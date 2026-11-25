#!/usr/bin/env bash
# Build a single-folder macOS .app bundle with PyInstaller
set -euo pipefail

python -m pip install "pyinstaller>=6.0.0"
pyinstaller --noconfirm --clean screenpilot.spec
echo "Built: dist/ScreenPilot.app (and dist/ScreenPilot/)"
echo "Note: Unsigned builds trigger Gatekeeper; see docs/PLATFORM_NOTES.md for signing/notarization."
