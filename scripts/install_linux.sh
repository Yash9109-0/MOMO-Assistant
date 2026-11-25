#!/usr/bin/env bash
# ScreenPilot installation script for Ubuntu/Fedora on X11
set -euo pipefail

if command -v apt-get >/dev/null 2>&1; then
  echo "Installing Ubuntu/Debian system packages..."
  sudo apt-get update
  sudo apt-get install -y \
    python3-venv python3-tk python3-xlib \
    portaudio19-dev xdotool scrot gnome-screenshot xclip libxcb-cursor0
elif command -v dnf >/dev/null 2>&1; then
  echo "Installing Fedora system packages..."
  sudo dnf install -y \
    python3-tkinter python3-xlib \
    portaudio-devel xdotool scrot gnome-screenshot xclip xcb-util-cursor
else
  echo "Unsupported package manager. Ensure portaudio, xdotool, scrot, xclip, python3-tk, python3-xlib, and libxcb-cursor0 are installed."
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

echo "Done! Run on an X11 session with: source .venv/bin/activate && python -m screenpilot"
