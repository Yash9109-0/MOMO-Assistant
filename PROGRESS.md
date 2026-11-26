# ScreenPilot Progress

## Done
- **Project Scaffold**: Created directory layout under `src/screenpilot/` (`core/`, `llm/`, `screen/`, `control/`, `voice/`, `ui/`), `tests/`, `pyproject.toml`, `requirements.txt`, `settings.yaml`, `.env.example`, `.gitignore`, `README.md`.
- **Configuration (`config.py`)**: Implemented Pydantic v2 settings models (`OpenRouterSettings`, `AgentSettings`, `InputSettings`, `VoiceSettings`, `HotkeysSettings`, `Settings`) with `settings.yaml` loading, `.env` support, and environment variable overrides.
- **Minimal App Entry (`main.py`, `__main__.py`)**: Implemented PySide6 `"ScreenPilot ready"` window with `python -m screenpilot` and `--headless-check` support.
- **Screen Layer (`screen/`)**:
  - `capture.py`: `CapturedFrame` dataclass, `ScreenCapturer` protocol, `MssScreenCapturer` (multi-monitor, cursor monitor selection, region capture, downscaling, JPEG base64 / data URL helpers).
  - `coords.py`: `normalized_to_screen` and `screen_to_normalized` with documented handling for Windows DPI, macOS Retina, Linux X11, image downscaling, and monitor offsets.
  - `overlay.py`: `draw_grid` (A–J, 1–10), `draw_marker`, `parse_cell_label`, and `zoom_refine` crop/upscale flow.
  - `debug.py`: CLI debug utility (`python -m screenpilot.screen.debug`, with `--synthetic` fallback for headless sessions).
- **Action Schema & Safety Stub (`core/schema.py`, `core/safety.py`)**:
  - `schema.py`: Defined `ModelReply` and the 10-action discriminated union (`click`, `move`, `drag`, `scroll`, `type`, `key`, `open_app`, `open_url`, `wait`, `screenshot_zoom`), plus `parse_model_reply()` for fenced/prose JSON extraction and `ModelReplyParseError` self-correction hints.
  - `safety.py`: Added `check_action()` stub returning `"allowed"`.
- **Control Layer (`control/`)**:
  - `platform_utils.py`: OS detection (`windows`, `macos`, `linux`), Linux X11/Wayland detection with Wayland warning, DPI scale, paste modifier, and screen size helpers.
  - `keys.py`: Cross-platform key alias normalization (`cmd`/`super`/`meta` -> `command` on macOS, `win` elsewhere; `ctrl` preserved on macOS) and `ALLOWED_KEYS` validation.
  - `executor.py`: Implemented `Executor` (`FAILSAFE=True`, smooth mouse movement, `screen/coords.py` conversion + clamping, `pyperclip` paste+restore for non-ASCII/long text, OS-specific `open_app`, `webbrowser` `open_url`, and `check_action()` gating).
- **LLM Layer (`llm/`)**:
  - `openrouter_client.py`: Async `OpenRouterClient` using `httpx.AsyncClient` (`/chat/completions`), handling 401, 402/403, 429 (`Retry-After` / reset headers), 5xx, timeouts, malformed/in-body error responses, and exponential backoff with jitter (never logging API keys).
  - `model_router.py`: `ModelRouter` with per-model cooldowns, last-working-model preference, `TokenBucket` RPM limiter, daily request counter, and `fetch_free_vision_models()` with settings fallback.
  - `prompts.py`: `SYSTEM_PROMPT` (10x10 grid + 0-1000 coords + JSON schema + 3 examples + safety/prompt-injection rules) and `build_messages()` (last 6 history steps + 1 screenshot).
- **Voice Layer (`voice/`)**:
  - `recorder.py`: 16 kHz mono `SoundDeviceRecorder` with device listing/selection and clear `NoMicrophoneError` / `MicrophonePermissionError` handling.
  - `vad.py`: `VadSegmenter` using `webrtcvad` (~0.8s trailing silence, 0.3s minimum, 30s max utterance).
  - `stt.py`: `SpeechToText` wrapping `faster-whisper` with background lazy loading, status callbacks, and `clean_transcript()` artifact/hallucination filtering.
  - `hotkeys.py`: `HotkeyManager` via `pynput` for push-to-talk (hold/release), window toggle, and emergency stop.
  - `tts.py`: Optional interruptible `TextToSpeech` via `pyttsx3`.
  - `service.py`: `VoiceService` coordinating push-to-talk / toggle / continuous modes, wake-word filter, and local voice commands (`stop`, `cancel`, `pause`, `resume`, `yes`, `no`) off the UI thread.
  - `demo.py`: CLI `python -m screenpilot.voice.demo` for single-utterance recording and timing.
- **Core Agent & Planning (`core/`)**:
  - `history.py`: `RunHistory` with in-memory step summaries and optional per-run screenshot/JSON logging under `runs/`.
  - `safety.py`: `check_action()` (blocked apps/sites, dangerous key combos, destructive text patterns, terminal apps) and `describe_action()`.
  - `planner.py`: `Planner` wrapping `ModelRouter` + `build_messages` + `parse_model_reply` with 1 self-correction retry.
  - `agent.py`: `Agent` observe-plan-act-verify loop with window hide/show hooks, `need_user` / confirmation callbacks, pause/resume, emergency stop, and `max_steps` limit.
- **PySide6 UI (`ui/`, `main.py`, `config.py`)**:
  - `styles.py`: Dark/light QSS themes following OS color scheme.
  - `worker.py`: `AgentWorker`, `AgentThreadController`, and `VoiceBridge` marshaling background threads onto Qt signals.
  - `settings_dialog.py`: 5-tab settings dialog (General, AI with keyring/API test/model fetch, Voice with live mic level meter, Safety, Hotkeys).
  - `tray.py`: System tray icon with Show/Hide, Pause/Resume, Stop, Settings, Quit.
  - `chat_window.py`: 380x520 frameless rounded always-on-top draggable chat window, translucent when idle, input-mode switching + first-run dialog, `need_user` Yes/No panel, dangerous-action countdown confirmation dialog, `Esc` stop, and hide-during-action hooks.
- **Safety & Privacy (`core/safety.py`, `safety_rules.yaml`, `screen/overlay.py`, `control/platform_utils.py`)**:
  - `safety.py`: Full `Allowed | NeedsConfirmation | Blocked` policy engine backed by user-editable `safety_rules.yaml`, prompt-injection defense (`detect_prompt_injection`), `is_sensitive_window()`, and `TaskBudget` hourly task cap.
  - Privacy & Permissions: First-run privacy notice in `FirstRunModeDialog`, `blur_regions()` Gaussian blur before sending screenshots, `delete_all_logs()` + UI button, active window title detection, and `check_platform_permissions()` for macOS/Linux/Windows.
  - Emergency Stop: `<ctrl>+<alt>+<shift>+x` hotkey, `pyautogui.FAILSAFE`, UI Stop button, spoken `"stop"`, interruptible sleeps, `Executor.release_all_inputs()`, and tray notification.
- **Cross-Platform Hardening (`control/`, `llm/prompts.py`, `voice/stt.py`, `scripts/`, `docs/`)**:
  - `control/keys.py` & `llm/prompts.py`: Added `COMMON_SHORTCUTS` table per OS and `build_system_prompt()` injecting active OS + shortcuts into `Planner`.
  - `control/platform_utils.py` & `control/executor.py`: Added `APP_ALIASES` / `resolve_app_candidates()` (`chrome`, `vscode`, `terminal`, `files`, `notepad`, etc.).
  - `voice/stt.py` & `config.py`: Added configurable `voice.model_dir` (`models/whisper`) and clear offline first-run error message.
  - `screen/capture.py` & `ui/chat_window.py`: Wrapped `ScreenShotError` into `ScreenCaptureUnavailableError`; added `self._tts.stop()` in `closeEvent`.
  - `scripts/`: Added `install_windows.ps1`, `install_macos.sh`, and `install_linux.sh`.
  - `docs/PLATFORM_NOTES.md`: Documented Windows, macOS, Linux, and general edge-case limitations and fixes.
- **Quality, Packaging, Onboarding & Docs**:
  - `tests/test_agent_integration.py`: Full end-to-end integration tests with fake OpenRouter server (`httpx.MockTransport`).
  - `ui/wizard.py`: 7-step `FirstRunWizard` (Welcome, Privacy Notice, OpenRouter API Key, Input Mode, Mic Test, Whisper Download, Safe Calculator Demo).
  - `Makefile`, `scripts/test.sh`, `.github/workflows/ci.yml`: Automated test/coverage shortcuts and 3-OS GitHub Actions CI.
  - `screenpilot.spec`, `scripts/build_windows.ps1`, `scripts/build_macos.sh`, `scripts/build_linux.sh`: Single-folder PyInstaller packaging.
  - `README.md`, `LICENSE` (MIT), `CONTRIBUTING.md`, `docs/PLATFORM_NOTES.md`: Complete documentation.

## Final Status
- All core subsystems (`screen`, `control`, `llm`, `core`, `voice`, `ui`), onboarding wizard, safety/privacy guardrails, packaging specs, CI, and documentation are implemented and verified.
- Core module coverage (`schema`, `coords`, `safety`, `model_router`, `agent`) is >= 80% across the board.

## Bug Fixes
- **No reply / `QObject::setParent` thread error + 404 default models**:
  - **Root cause**: (1) `w.error_occurred` and `vb.error_occurred` in `chat_window.py` were connected to Python `lambda`s without a `QObject` receiver, causing PySide6 to invoke `add_agent_bubble` / `add_step_line` on the worker thread instead of the UI thread (`QObject::setParent: Cannot set parent, new parent is in a different thread`). (2) The 3 default `:free` vision models in `settings.yaml` / `config.py` returned HTTP 404 on OpenRouter.
  - **Fix**: Replaced those `lambda` connections with `@Slot(str)` methods (`_on_worker_error`, `_on_voice_error`) on `ChatWindow`, updated `DEFAULT_FREE_VISION_MODELS` and `settings.yaml` to currently live free vision models (`google/gemma-4-26b-a4b-it:free`, `google/gemma-4-31b-it:free`, `nvidia/nemotron-3.5-super-vl:free`, `openrouter/free`), and added `test_chat_window_worker_error_renders_on_ui_thread` in `tests/test_ui.py`.
  - **Verify**: Run `.venv\Scripts\pytest.exe -v`, `.venv\Scripts\ruff.exe check .`, and `.venv\Scripts\python.exe -m screenpilot`.
- Implement `voice/` and `ui/`.

## Known Issues
- Live `mss` screen capture (`BitBlt`) raises `ScreenShotError: Access is denied` in locked or non-interactive Windows sessions (such as automated CI/headless environments); use `--synthetic` in `screenpilot.screen.debug` when no interactive display session is available.
- **LLM Multi-Provider, Ollama & Intent Routing (`llm/`)**:
  - `llm/providers.py`: `LLMProvider` protocol, `OpenRouterProvider`, `OllamaProvider` (`/api/tags`, `/api/show` vision detection, `180s` timeout, `keep_alive: 10m`), and `GenericOpenAICompatibleProvider`.
  - `llm/openrouter_client.py` & `llm/model_router.py`: Error classification (`429` exponential 20s->300s / daily reset, `404` ZDR session disable + single notice, `404` model-not-found pruning, `401` invalid key), startup `/models` pruning with `openrouter/free` last, and `AllModelsFailedError` recovery timing + auto-retry.
  - `llm/intent.py` & `ui/chat_window.py`: Rule-based + text-only LLM intent classifier so casual chat skips screenshots and the agent loop.
  - `ui/settings_dialog.py`: Added Ollama URL + Test button and drag-to-reorder model list.
  - `README.md`: Added "Unlimited Free Mode with Ollama (Local)" section.
