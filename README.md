# ScreenPilot

**ScreenPilot** is a cross-platform (Windows, macOS, Linux/X11) desktop agent that observes your screen, plans with free vision-capable models on OpenRouter, and controls your mouse and keyboard via text chat or local offline voice commands.

![ScreenPilot Demo](docs/demo-placeholder.gif)
*(GIF placeholder — record a short clip of ScreenPilot running a task and save it as `docs/demo-placeholder.gif`.)*

> **⚠️ Supervision Disclaimer:** ScreenPilot controls a real mouse and keyboard and uses vision LLMs that can make mistakes, misread UI elements, or take unintended actions. **Always supervise the agent** while it runs and keep your hand near the emergency-stop hotkey (`Ctrl+Alt+Shift+X`) or move the cursor to the top-left corner (`pyautogui` fail-safe).

---

## Features

- **Observe → Plan → Act → Verify Loop**: Captures the active monitor, overlays an optional 10×10 coordinate grid (`A1`–`J10`), requests strict JSON actions from OpenRouter `:free` vision models, and verifies each step on the next screenshot.
- **100% Free Local Voice**: Uses `sounddevice` + `webrtcvad` + CPU `faster-whisper` (`base.en`, `int8`) for unlimited offline speech-to-text, plus optional `pyttsx3` offline TTS.
- **Floating PySide6 UI**: 380×520 always-on-top rounded chat window with dark/light OS theming, system tray icon, tabbed Settings dialog, and a 7-step first-run onboarding wizard.
- **Defense-in-Depth Safety**: YAML-backed `Allowed` / `NeedsConfirmation` / `Blocked` rules, prompt-injection detection, sensitive-window pause, region blurring, hourly task cap, and instant emergency stop.

---

## Installation

### Automated Scripts

- **Windows 10/11 (PowerShell)**:
  ```powershell
  .\scripts\install_windows.ps1
  ```
- **macOS 12+ (Intel & Apple Silicon)**:
  ```bash
  bash scripts/install_macos.sh
  ```
- **Linux (Ubuntu / Fedora on X11)**:
  ```bash
  bash scripts/install_linux.sh
  ```

### Manual Installation

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e . --no-deps
```

See [docs/PLATFORM_NOTES.md](docs/PLATFORM_NOTES.md) for OS-specific permissions (macOS Screen Recording, Accessibility, Input Monitoring, Microphone; Linux X11 vs Wayland; Windows elevated windows).

---

## Quick Start

1. Run ScreenPilot:
   ```bash
   python -m screenpilot
   ```
2. Complete the **First-Run Wizard** (accept privacy notice, paste your OpenRouter API key, pick Voice/Text/Both, test your mic, and optionally run the calculator demo).
3. Or verify startup headlessly:
   ```bash
   python -m screenpilot --headless-check
   ```

---

## Getting an OpenRouter API Key & Choosing Free Models

1. Sign in at [https://openrouter.ai/keys](https://openrouter.ai/keys) and create a free API key.
2. Paste it in the **First-Run Wizard**, **Settings → AI** (stored in your OS keyring with `.env` fallback), or `.env` (`OPENROUTER_API_KEY=sk-or-v1-...`).
3. **Free Vision Models**: ScreenPilot only uses `:free` vision models configured in `settings.yaml` (`openrouter.models`) and automatically fails over to the next model on rate limits (`429`) or errors.
   - Use **Settings → AI → Fetch free vision models** to refresh the list from OpenRouter's `/models` endpoint.
   - Prefer models with strong instruction-following and vision support (e.g. Gemini Flash `:free`, Qwen VL `:free`, Llama Vision `:free`).

---

## Unlimited Free Mode with Ollama (Local)

For **truly unlimited, zero-rate-limit, 100% private** desktop control, run a local vision model with [Ollama](https://ollama.com):

1. Install Ollama from [https://ollama.com](https://ollama.com).
2. Pull a local vision model:
   ```bash
   ollama pull gemma3:4b
   # or for higher accuracy on stronger GPUs/CPUs:
   ollama pull qwen2.5vl:7b
   ```
3. Start Ollama (`ollama serve` if not already running).
4. ScreenPilot automatically detects Ollama on `http://localhost:11434` at startup and **prefers local Ollama vision models first**, falling back to OpenRouter free models only if needed. You can also test and benchmark your local model in **Settings → AI → Test Ollama / Benchmark local model**.

### Hardware Profiles (`hardware_profile`)

ScreenPilot defaults to the **`low_vram`** profile (tuned for 4 GB VRAM / 8 GB RAM systems such as Ryzen 5 + RTX 3050):
- **Ollama model order**: `qwen2.5vl:3b` → `gemma3:4b`
- **Ollama options**: `num_ctx: 3072`, `num_predict: 400`, `temperature: 0.1`, `keep_alive: 10m`, `screenshot_max_width: 960`
- **Whisper**: `base.en` on `cpu` (`int8`) to preserve GPU VRAM for Ollama
- **Auto-escalation**: If the local model outputs invalid JSON or repeats the same action twice in a row, that single step escalates to OpenRouter `:free` and then returns to local Ollama on the next step.

---

## Voice Tips & Whisper Model Selection

ScreenPilot runs `faster-whisper` locally on CPU (`compute_type: int8`):

| Model | Speed (CPU) | RAM | Best For |
|---|---|---|---|
| `tiny.en` / `tiny` | Fastest | ~400 MB | Older/slow CPUs, quick short commands |
| `base.en` / `base` *(default)* | Fast | ~500 MB | Most laptops/desktops; good accuracy/speed balance |
| `small.en` / `small` | Moderate | ~1 GB | Modern multi-core CPUs when higher accuracy is needed |
| `medium.en` / `medium` | Slow on CPU | ~2.5 GB | Fast desktops when maximum local accuracy is preferred |

- **Local voice commands** work immediately without calling the LLM: `"stop"`, `"cancel"`, `"pause"`, `"resume"`, `"yes"`, `"no"`.
- **Push-to-talk** (`Ctrl+Shift+Space` by default) is recommended over continuous listening to avoid accidental triggers.

---

## Default Hotkeys

| Action | Default Shortcut | Where Configurable |
|---|---|---|
| Emergency Stop | `Ctrl+Alt+Shift+X` | `settings.yaml` / Settings → Hotkeys |
| Toggle Floating Window | `Ctrl+Alt+S` | `settings.yaml` / Settings → Hotkeys |
| Push-to-Talk | `Ctrl+Shift+Space` | `settings.yaml` / Settings → Voice & Hotkeys |
| Stop Running Task (in window) | `Esc` | Built-in |
| Hardware Mouse Fail-Safe | Move mouse to top-left `(0, 0)` | `pyautogui.FAILSAFE = True` |

---

## Safety & Privacy Model

- **Three-tier action checks** (`safety_rules.yaml` + `core/safety.py`):
  - **Allowed**: Standard navigation, typing normal text, scrolling, zooming.
  - **NeedsConfirmation**: Deleting files, terminal `rm`/`del`/`format`, sending emails/messages, purchases/payments, installing software, system settings, `sudo`/admin prompts, closing unsaved work.
  - **Blocked**: Typing passwords/PINs/2FA/card numbers/private keys, blocked apps/sites, `rm -rf /`, disk formatting, registry edits, disabling firewall/antivirus.
- **Prompt-Injection Defense**: Rejects actions whose reasoning quotes or obeys instructions found inside screenshots or web pages.
- **Privacy**: Sensitive window titles (banking, password managers, incognito) pause and ask before capturing; `safety.blur_regions` blurs configured screen areas; run logs are local-only under `runs/` and can be disabled or wiped with **Settings → Safety → Delete all logs**.

---

## Troubleshooting

- **Microphone not found / permission denied**:
  - Check **Settings → Voice** mic dropdown and level meter.
  - On macOS, grant Microphone access in *System Settings → Privacy & Security → Microphone*.
  - On Linux, ensure `portaudio19-dev` (Ubuntu) or `portaudio-devel` (Fedora) is installed.
- **Clicks land in the wrong place**:
  - Run `python -m screenpilot.screen.debug` (or `--synthetic` in headless environments) and inspect `./debug/gridded.png` and `./debug/marker.png`.
  - Check [docs/PLATFORM_NOTES.md](docs/PLATFORM_NOTES.md) for Windows mixed-DPI and macOS Retina notes.
- **Rate limited (`429`)**:
  - Free OpenRouter models have per-minute and daily caps. Add multiple `:free` vision models in **Settings → AI** so `ModelRouter` can fail over automatically.
- **Wayland on Linux**:
  - `mss` and `pyautogui` do not work natively on Wayland. Log into an **X11 (Xorg)** session.

---

## FAQ

- **Does ScreenPilot cost money?** No. All voice processing runs locally on CPU (`faster-whisper`), and the LLM router targets `:free` OpenRouter models.
- **Are screenshots stored on a server?** ScreenPilot only stores logs locally (`runs/`, disabled if `save_run_logs: false`). However, each step sends the current screenshot to OpenRouter and the selected free model provider—never run it with sensitive data visible.
- **How do I package a standalone executable?** Run `.\scripts\build_windows.ps1`, `bash scripts/build_macos.sh`, or `bash scripts/build_linux.sh` using [screenpilot.spec](file:///d:/MOMO/screenpilot.spec).

---

## License

MIT — see [LICENSE](LICENSE).
