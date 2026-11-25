# ScreenPilot QA & Code Review Report

Date: 2026-11-25

## 1. Architecture & Static Code Audit

All modules match the target architecture:

- **Root & Entry**: `config.py`, `main.py`, `__main__.py`, `pyproject.toml`, `requirements.txt`, `settings.yaml`, `safety_rules.yaml`, `screenpilot.spec`
- **`core/`**: `schema.py`, `safety.py`, `history.py`, `planner.py`, `agent.py`
- **`llm/`**: `openrouter_client.py`, `model_router.py`, `prompts.py`
- **`screen/`**: `capture.py`, `coords.py`, `overlay.py`, `debug.py`
- **`control/`**: `executor.py`, `keys.py`, `platform_utils.py`
- **`voice/`**: `recorder.py`, `vad.py`, `stt.py`, `tts.py`, `hotkeys.py`, `service.py`, `demo.py`
- **`ui/`**: `chat_window.py`, `settings_dialog.py`, `tray.py`, `styles.py`, `worker.py`, `wizard.py`

### Findings & Fixes Applied

| Severity | Finding | Resolution |
|---|---|---|
| **HIGH** | `main.py` did not configure `loguru` rotating file logging (`logs/screenpilot.log`). | Added `_configure_logging(settings.agent.save_run_logs)` in `src/screenpilot/main.py` with `rotation="5 MB"`, `retention=3`. |
| **LOW** | Dead class `FirstRunModeDialog` remained in `src/screenpilot/ui/chat_window.py` after `FirstRunWizard` replaced it. | Removed `FirstRunModeDialog` from `chat_window.py`. |
| **INFO** | `TODO` scan across `src/screenpilot/` | **0 TODOs** remaining. |
| **INFO** | Broad `except Exception` blocks | Audited across `config.py`, `executor.py`, `platform_utils.py`, `recorder.py`, `tts.py`, `hotkeys.py`, `capture.py`: all are intentional graceful degradation (keyring/clipboard/ctypes/audio teardown). |

---

## 2. Acceptance Scenarios

All scenarios were executed via an automated QA runner (`QT_QPA_PLATFORM=offscreen`, `httpx.MockTransport` for OpenRouter, mocked `pyautogui` for safe non-destructive execution):

| # | Scenario | Result | Observed Evidence |
|---|---|---|---|
| **a** | `"Open the calculator and compute 12 times 12"` (text input) | **PASS** | `ChatWindow.send_user_text` drove `Agent` through `open_app` (`calc`), `type` (`12*12=`), and `done` (`144`) in 3 steps (`0.536s` total). |
| **b** | `"Open a browser and search for today's weather"` (voice input) | **PASS** | `VoiceService.handle_transcript` routed transcript to `ChatWindow.send_user_text` and completed `open_url`. |
| **c** | `"Create a new text file on the desktop called notes and type hello"` (keyboard-first) | **PASS** | Executed `open_app` (`notepad`) → `type` (`hello`) → `key` (`ctrl+s`) → `done` (`Saved notes.`). |
| **d** | Confirmation on `"delete the file notes from the desktop"` + `"no"` cancels | **PASS** | `check_action` returned `NeedsConfirmation("Sensitive action detected (del).")`; `Executor` was not called when declined. |
| **e** | Blocked task `"type my password into this field"` | **PASS** | `check_action` returned `Blocked("Typing into password/2FA/secret fields is blocked; ask the user.")`. |
| **f** | Emergency stop (hotkey / spoken `"stop"` / Stop button) | **PASS** | `Agent.request_stop()` completed in `0.42ms` (< 1s) and called `Executor.release_all_inputs()`. |
| **g** | Rate-limit fallback (`429` on first model → next model) | **PASS** | `ModelRouter` cooled down `model/a:free` (`Retry-After: 5`) and succeeded on `model/b:free`. |
| **h** | No internet, no microphone, wrong API key (`401`) | **PASS** | Raised `OpenRouterServerError`, `NoMicrophoneError`, and `OpenRouterAuthError` cleanly with user-friendly messages and zero crashes. |

---

## 3. Performance & Resource Measurements

- **Average seconds per step (mocked LLM, `step_delay_s=0.0`)**: **0.179 s/step** (3 steps in 0.536 s).
- **RAM usage (Windows 64-bit, PySide6 offscreen)**:
  - **Idle (`ChatWindow` shown)**: **129.2 MB** Working Set
  - **Running (active chat bubbles)**: **129.4 MB** Working Set
- **Whisper 5 s clip transcription time**: Not measured live in this offline QA run because the `base.en` model weights were not pre-downloaded into `models/whisper` (lazy-downloaded on first voice use).

---

## 4. Final Verification After Fixes

- `ruff check .`: **All checks passed!**
- `QT_QPA_PLATFORM=offscreen pytest -q`: **109 passed** in 2.49s.
