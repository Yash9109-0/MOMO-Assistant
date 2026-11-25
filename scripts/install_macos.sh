#!/usr/bin/env bash
# ScreenPilot installation script for macOS 12+ (Intel & Apple Silicon)
set -euo pipefail

if command -v brew >/dev/null 2>&1; then
  echo "Installing PortAudio via Homebrew (for sounddevice)..."
  brew install portaudio || true
else
  echo "Warning: Homebrew not found. Install portaudio manually if sounddevice fails."
fi

python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps

if [ ! -f .env ] && [ -f .env.example ]; then
  cp .env.example .env
  echo "Created .env from .env.example. Add your OPENROUTER_API_KEY."
fi

echo "Done! Grant Screen Recording, Accessibility, and Microphone permissions in:"
echo "  System Settings -> Privacy & Security"
echo "Run with: source .venv/bin/activate && python -m screenpilot"
